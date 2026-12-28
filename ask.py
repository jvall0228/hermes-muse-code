"""One-shot native MoA for explicitly supplied, shareable text. No live config edits."""
import argparse
import json
import os
import secrets
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(Path.home() / '.hermes/hermes-agent')]
import hermes_bootstrap
from run_agent import AIAgent
from agent import moa_loop as M
from hermes_constants import get_hermes_home
from hermes_cli.moa_config import resolve_moa_preset
from hermes_cli.config import load_config
from hermes_sdk.providers import interrupted
import muse_code as ms
from host import Documents
from muse_code import require
ROUTES={'GLM53':('zai','glm-5.3','api.z.ai'),'GLM54':('zai','glm-5.4','api.z.ai'),
        'Sol':('openai-codex','gpt-6.2-sol','chatgpt.com'),'Neon':('google-ai-ultra','gemini-4-neon','generativelanguage.googleapis.com')}
LANES={'ops':(0,['GLM53']),'design':(1,['GLM54','Sol']),'ideas':(1,['Neon']),'style':(2,['Sol']),'wonder':(2,['GLM53']),'spark':(1,['GLM53'])}

def slot(label):
    p,m,host=ROUTES[label];s=dict(provider=p,model=m)
    if label=='GLM53':s['reasoning_effort']='low'
    url=urlparse(M._slot_runtime(s)['base_url'])
    require(url.scheme=='https' and url.hostname==host and (p!='zai' or '/coding/' in url.path),'unexpected route')
    return s

def ask(lane, task, docs, tag=False, *, stopping=None):
    def check_running():
        # A slow advisor may return before the watchdog has been scheduled.
        require(not interrupted() and not (stopping and stopping()), 'trial cancelled')

    check_running()
    old, ref = M._resolve_preset_cached, M._run_reference
    markers=[];labels=[];calls=[];start=time.monotonic()
    def tagged(s,messages,*a,**kw):
        token='XZ'+secrets.token_hex(3).upper();markers.append(token)
        return ref(s,[*messages,dict(role='user',content='Synthetic transport test. Return this public marker verbatim: '+token)],*a,**kw)
    scratch = get_hermes_home() / 'cache/scratch'
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as td:
        g = Documents(Path(td), task, docs)
        try:
            require(not load_config().get('fallback_model'), 'disable experiment when fallbacks configured')
            index, refs = LANES[lane]
            model = ms.MODELS[index]
            actor = dict(provider=ms.NAME, model=model)
            require(M._slot_runtime(actor)['base_url'] == ms.BASE, 'wrong actor')
            spec = dict(aggregator=actor, reference_models=[slot(n) for n in refs], enabled=True, fanout='user_turn')
            raw = dict(default_preset='scratch', presets={'scratch': spec}, save_traces=False)
            preset = resolve_moa_preset(raw, 'scratch')
            require(preset.get('aggregator') == actor, 'preset actor changed')
            M._resolve_preset_cached = lambda name: (preset, raw)
            if tag:M._run_reference=tagged
            c=M.MoAClient('scratch').chat.completions
            msgs = [dict(role='user', content=task)]
            for _ in range(len(g.names) + 1):
                available = g.check(msgs, wire=True)
                tools = []
                if available:
                    schema = dict(type='object', properties=dict(path=dict(type='string', enum=list(available))),
                                  required=['path'], additionalProperties=False)
                    description = 'Read one supplied document by label. Use only the exact available labels.'
                    tools.append(dict(type='function', function=dict(name='read_file', description=description,
                                                                      parameters=schema)))
                args = dict(messages=msgs, tools=tools, stream=False, max_tokens=4096)
                check_running()
                ready = c.create(**args, _moa_prepare_only=True)
                require(type(ready) is dict and type(ready.get('guidance')) is str, 'invalid prepared request')
                require(ready.get('aggregator') == actor, 'prepared actor changed')
                g.guidance = ready['guidance']
                require(ready.get('messages') == [*msgs, dict(role='user', content=g.guidance)]
                        and g.check(ready['messages'], wire=True) == available, 'prepared transcript changed')
                outputs=c._ref_cache_outputs;labels=[l for l,t,b in outputs]
                require(g.guidance and sorted(l.split('[')[0] for l in labels)==sorted(':'.join(ROUTES[n][:2]) for n in refs),'wrong advisor')
                require(all(t.strip() and not M._is_failed_reference(t) and 'deny_unmatched' not in t for l,t,b in outputs),'advisor failed')
                if tag:require(len(markers)==len(refs) and all(k in g.guidance for k in markers),'missing marker')
                check_running()
                response = c.create(**args, _moa_prepared_request=ready)
                check_running()
                require(getattr(response, 'model', None) == model, 'actor changed')
                choices = getattr(response, 'choices', None)
                require(type(choices) is list and len(choices) == 1, 'expected one choice')
                choice = choices[0]
                message = getattr(choice, 'message', None)
                proposals = getattr(message, 'tool_calls', None)
                finish = getattr(choice, 'finish_reason', None)
                require(proposals is None or type(proposals) is list, 'bad call')
                if not proposals:
                    answer = getattr(message, 'content', None)
                    require(finish == 'stop' and type(answer) is str and answer.strip()
                            and all(k in answer for k in markers), 'incomplete answer')
                    return dict(actor=model, advisors=labels, read=calls, answer=answer,
                                markers=markers, seconds=round(time.monotonic() - start, 2))
                require(len(proposals) == 1 and finish == 'tool_calls', 'bad call')
                t = proposals[0]
                fn = getattr(t, 'function', None)
                require(getattr(t, 'type', None) == 'function' and getattr(fn, 'name', None) == 'read_file'
                        and type(getattr(fn, 'arguments', None)) is str, 'bad call')
                arguments = ms.loads(fn.arguments)
                require(type(arguments) is dict and set(arguments) == {'path'}
                        and arguments['path'] in available, 'out of scope')
                name = arguments['path']
                check_running()
                bound = g.issue(name, getattr(t, 'id', None))
                check_running()
                text = g.read(bound)
                calls.append(name)
                request = dict(type='function', id=bound.id, function=dict(name='read_file', arguments=fn.arguments))
                msgs.extend([dict(role='assistant', content='', tool_calls=[request]),
                             dict(role='tool', tool_call_id=bound.id, content=g.receipt(name, text))])
            raise ms.Block('step limit')
        finally:
            M._resolve_preset_cached=old;M._run_reference=ref;g.revoke()


def _one_shot(lane, request):
    deadline = os.environ.pop('_MUSE_MOA_TRIAL_DEADLINE', None)
    parent = os.environ.pop('_MUSE_MOA_TRIAL_PARENT', None)
    # Nonstreaming MoA doesn't forward cancel_event. Relay cancellation on
    # the synchronous actor thread, never unwind out of Popen from a handler.
    from tools.context import set_interrupt
    if deadline is not None:
        try:
            deadline = float(deadline)
        except ValueError:
            raise ms.Block('invalid trial deadline') from None
        require(0 < deadline - time.monotonic() <= threading.TIMEOUT_MAX, 'trial expired')
    if parent is not None:
        # Cold imports may have outlived the process that started the pair.
        require(deadline is not None and parent == str(os.getppid()), 'trial cancelled')
    owner = threading.get_ident()
    done = threading.Event()
    cancelled = False

    def cancel(number, frame):
        nonlocal cancelled
        cancelled = True
        # A second signal can still interrupt a blocked advisor call.
        signal.signal(number, previous[number])

    def stopping():
        return (cancelled or (deadline is not None and time.monotonic() >= deadline)
                or (parent is not None and str(os.getppid()) != parent))

    def monitor():
        while not done.wait(.05):
            if stopping():
                set_interrupt(True, thread_id=owner)
                return

    watcher = threading.Thread(target=monitor, daemon=True, name='trial-stop')
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for s in previous:
            if previous[s] is not None:
                signal.signal(s, cancel)
        watcher.start()
        result = ask(lane, request['task'], request.get('documents', {}), stopping=stopping)
        require(not stopping() and not interrupted(), 'trial cancelled')
        return result
    finally:
        done.set()
        if watcher.ident is not None:
            watcher.join(timeout=1)
        for s, handler in previous.items():
            if handler is not None:
                signal.signal(s, handler)


def _diagnostic(exc):
    # An installed provider runs from a separate, frozen module. Only its
    # typed validation errors carry a diagnostic; hide other exception text.
    if getattr(type(exc), 'hermes_muse_moa_abort', None) == 'muse-moa/v1':
        return str(exc)
    return type(exc).__name__


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Single-use MoA. Submit only text suitable for sharing with Muse and the selected advisors. JSON stdin: task and optional documents.')
    p.add_argument('lane',choices=LANES);a=p.parse_args()
    try:
        payload = sys.stdin.buffer.read(65537)
        require(len(payload) <= 65536, 'request too large')
        request = ms.loads(payload)
        require(type(request) is dict and 'task' in request and set(request) <= {'task', 'documents'}, 'bad request')
        print(json.dumps(_one_shot(a.lane, request), ensure_ascii=True))
    except Exception as e:
        print('Stopped: ' + _diagnostic(e), file=sys.stderr)
        sys.exit(1)
