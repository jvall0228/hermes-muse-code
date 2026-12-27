"""One-shot native MoA for explicitly supplied, shareable text. No live config edits."""
import sys,json,tempfile,argparse,time,secrets,os
from pathlib import Path
from urllib.parse import urlparse
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(Path.home()/'.hermes/hermes-agent')]
import hermes_bootstrap
from run_agent import AIAgent
from agent import moa_loop as M
from hermes_cli.moa_config import resolve_moa_preset
from hermes_cli.config import load_config
import muse_moa as ms
from host import Documents
from muse_moa import require
ROUTES={'GLM53':('zai','glm-5.3','api.z.ai'),'GLM54':('zai','glm-5.4','api.z.ai'),
        'Sol':('openai-codex','gpt-6.2-sol','chatgpt.com'),'Neon':('google-ai-ultra','gemini-4-neon','generativelanguage.googleapis.com')}
LANES={'ops':(0,['GLM53']),'design':(1,['GLM54','Sol']),'ideas':(1,['Neon']),'style':(2,['Sol']),'wonder':(2,['GLM53']),'spark':(1,['GLM53'])}

def slot(label):
    p,m,host=ROUTES[label];s=dict(provider=p,model=m)
    if label=='GLM53':s['reasoning_effort']='low'
    url=urlparse(M._slot_runtime(s)['base_url'])
    require(url.scheme=='https' and url.hostname==host and (p!='zai' or '/coding/' in url.path),'unexpected route')
    return s

def ask(lane,task,docs,tag=False):
    require(not load_config().get('fallback_model'),'disable experiment when fallbacks configured')
    index,refs=LANES[lane];model=ms.MODELS[index];actor=dict(provider=ms.NAME,model=model)
    require(M._slot_runtime(actor)['base_url']==ms.BASE,'wrong actor')
    spec=dict(aggregator=actor,reference_models=[slot(n) for n in refs],enabled=True,fanout='user_turn')
    raw=dict(default_preset='scratch',presets={'scratch':spec},save_traces=False)
    preset=resolve_moa_preset(raw,'scratch');old=M._resolve_preset_cached;ref=M._run_reference
    markers=[];labels=[];calls=[];start=time.monotonic()
    def tagged(s,messages,*a,**kw):
        token='XZ'+secrets.token_hex(3).upper();markers.append(token)
        return ref(s,[*messages,dict(role='user',content='Synthetic transport test. Return this public marker verbatim: '+token)],*a,**kw)
    with tempfile.TemporaryDirectory(dir=Path.home()/'.hermes/cache/scratch') as td:
        g=Documents(Path(td),task,docs)
        try:
            M._resolve_preset_cached=lambda name:(preset,raw)
            if tag:M._run_reference=tagged
            c=M.MoAClient('scratch').chat.completions
            msgs=[dict(role='user',content=task)];host_msgs=msgs.copy()
            for _ in range(len(docs)+1):
                available=g.check(host_msgs)
                tools=[dict(type='function',function=dict(name='read_file',description='Read one supplied document by label. Use only the exact available labels.',parameters=dict(type='object',properties=dict(path=dict(type='string',enum=list(available))),required=['path'],additionalProperties=False)))] if available else []
                args=dict(messages=msgs,tools=tools,stream=False,max_tokens=4096)
                ready=c.create(**args,_moa_prepare_only=True);g.guidance=ready['guidance']
                outputs=c._ref_cache_outputs;labels=[l for l,t,b in outputs]
                require(g.guidance and sorted(l.split('[')[0] for l in labels)==sorted(':'.join(ROUTES[n][:2]) for n in refs),'wrong advisor')
                require(all(t.strip() and not M._is_failed_reference(t) and 'deny_unmatched' not in t for l,t,b in outputs),'advisor failed')
                if tag:require(len(markers)==len(refs) and all(k in g.guidance for k in markers),'missing marker')
                r=c.create(**args,_moa_prepared_request=ready);m=r.choices[0].message
                require(r.model==model,'actor changed')
                if not m.tool_calls:
                    require(r.choices[0].finish_reason=='stop' and m.content.strip() and all(k in m.content for k in markers),'incomplete answer')
                    return dict(actor=model,advisors=labels,read=calls,answer=m.content,markers=markers,seconds=round(time.monotonic()-start,2))
                require(len(m.tool_calls)==1 and r.choices[0].finish_reason=='tool_calls','bad call')
                t=m.tool_calls[0];arguments=ms.loads(t.function.arguments)
                require(t.type=='function' and t.function.name=='read_file' and set(arguments)=={'path'} and arguments['path'] in available,'out of scope')
                name=arguments['path'];bound=g.issue(name,t.id);text=g.read(bound);calls.append(name)
                host_msgs.extend([dict(role='assistant',content='',tool_calls=[dict(type='function',id=bound.id,function=vars(bound.function))]),dict(role='tool',tool_call_id=bound.id,content=json.dumps({name:text}))])
                msgs.extend([dict(role='assistant',content='',tool_calls=[dict(type='function',id=t.id,function=t.function.model_dump())]),dict(role='tool',tool_call_id=t.id,content=json.dumps({name:text}))])
            raise ms.Block('step limit')
        finally:
            M._resolve_preset_cached=old;M._run_reference=ref;g.revoke()

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Single-use MoA. Submit only text suitable for sharing with Muse and the selected advisors. JSON stdin: task and optional documents.')
    p.add_argument('lane',choices=LANES);a=p.parse_args()
    try:
        payload=sys.stdin.buffer.read(65537);require(len(payload)<=65536,'request too large');request=ms.loads(payload);require(type(request) is dict and set(request)<= {'task','documents'},'bad request')
        print(json.dumps(ask(a.lane,request['task'],request.get('documents',{})),ensure_ascii=True))
    except Exception as e:
        print('Stopped: '+(str(e) if isinstance(e,ms.Block) else type(e).__name__),file=sys.stderr);sys.exit(1)
