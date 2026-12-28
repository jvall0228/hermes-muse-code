"""Agent-level offline regression test; never import or run against a live profile.

Use Hermes Python, e.g. python -I -B /absolute/path/replay_check.py moa.
The synthetic home has no model credentials. Test each route in a fresh process.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
MODEL = 'muse-ember-1.1'
PRESET = 'isolated-ember'
GUARD = 'muse-code-guard'


def prepare(home):
    os.environ['HERMES_HOME'] = str(home)
    plugin = home / 'plugins/model-providers/muse-code'
    shutil.copytree(ROOT / 'muse_code', plugin, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'muse_code_guard', home / 'plugins' / GUARD)
    slot = dict(provider='muse-code', model=MODEL)
    # No fanout or credentials: exercise only the real aggregator and recovery loop.
    composition = dict(enabled=False, aggregator=slot, reference_models=[slot])
    config = dict(plugins=dict(enabled=[GUARD]),
                  moa=dict(default_preset=PRESET, presets={PRESET: composition}, save_traces=False))
    (home / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    return plugin


def offline(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system',
                 'os.exec', 'os.posix_spawn'}:
        raise RuntimeError('No external calls permitted in this test')


def progress_controls(m, aux, client, provider, model):
    """Accumulate a proposal without dispatch; cancel a second before iteration."""
    tool = dict(type='function', function=dict(name='lookup', parameters=dict(
        type='object', properties={'key': {'type': 'string'}}, required=['key'])))
    options = dict(model=model, messages=[dict(role='user', content='offline')], tools=[tool])
    decision = m.encode(dict(kind='lookup', answer='{"key":"one"}'))
    original = m.BufferedStream.__next__
    for cancel in (False, True):
        ids = []

        def consume(stream):
            if stream._chunk is not None:
                proposal, = stream._chunk.choices[0].delta.tool_calls
                assert proposal.index == 0 and proposal.id
                ids.append(proposal.id)
                if cancel:
                    stream._request.cancelled.set()
            return original(stream)

        with aux.aux_progress_hook(lambda *a, **k: None), patch.object(
                m.Client, 'infer', return_value=decision) as attempts, patch.object(
                m.BufferedStream, '__next__', new=consume):
            try:
                result = aux._create_with_progress(client, options, task='moa_aggregator', provider=provider)
            except m.Block as error:
                assert cancel and 'cancelled' in str(error)
            else:
                assert not cancel and result.model == MODEL
                choice, = result.choices
                call, = choice.message.tool_calls
                assert choice.finish_reason == 'tool_calls' and not choice.message.content
                assert [call.id] == ids and call.type == 'function' and call.function.name == 'lookup'
                assert json.loads(call.function.arguments) == {'key': 'one'}
            assert attempts.call_count == len(ids) == 1
    print('tool streamed and late cancel blocked without replay')


def run(mode, home):
    plugin = prepare(home)
    sys.path.insert(0, str(Path.home() / '.hermes/hermes-agent'))
    import hermes_bootstrap  # noqa: F401
    from run_agent import AIAgent
    from providers import get_provider_profile
    from hermes_cli.config import get_config_path, load_config
    from agent import moa_loop, auxiliary_client
    from agent.error_classifier import classify_api_error

    assert get_config_path() == home / 'config.yaml' and not load_config().get('fallback_model')
    m = sys.modules[type(get_provider_profile('muse-code')).__module__]
    for file in plugin.glob('*.py'):
        loaded = Path(m.__file__).parent / file.name
        assert hashlib.sha256(loaded.read_bytes()).digest() == hashlib.sha256(file.read_bytes()).digest()
    resolved, _ = moa_loop._resolve_preset_cached(PRESET)
    assert not resolved['enabled'] and resolved['aggregator'] == dict(provider=m.NAME, model=MODEL)
    sys.addaudithook(offline)
    route = dict(provider=m.NAME, model=MODEL, base_url=m.BASE, api_key=m.NAME)
    if mode == 'moa':
        route = dict(provider=mode, model=PRESET, base_url='moa://local', api_key=mode)
        from agent.model_metadata import get_model_context_length
        assert get_model_context_length(PRESET, provider=mode, base_url='moa://local') == m.CONTEXT_HINT
    if mode == 'moa-progress':
        facade = moa_loop.MoAClient(PRESET)
        progress_controls(m, auxiliary_client, facade, 'moa', PRESET)
        request = dict(model=PRESET, messages=[dict(role='user', content='offline progress check')])
        # Aggregate a real validated SDK chunk through the same fallback-prone
        # seam, with deterministic input instead of sending an external request.
        with auxiliary_client.aux_progress_hook(lambda *a, **k: None), patch.object(
                m.Client, 'infer', return_value=m.encode(dict(kind='final', answer='observed'))) as valid:
            response = auxiliary_client._create_with_progress(facade, request, task='moa_aggregator', provider='moa')
            assert response.choices[0].message.content == 'observed' and valid.call_count == 1
        # A hard error is not grounds to repeat the same call with streaming disabled.
        with auxiliary_client.aux_progress_hook(lambda *a, **k: None), patch.object(
                m.Client, 'infer', side_effect=m.Block('unexpected Muse event')) as attempts:
            try:
                auxiliary_client._create_with_progress(facade, request, task='moa_aggregator', provider='moa')
            except auxiliary_client._ClassifiedAttempt as exc:
                # This lower-level seam returns a typed envelope to its caller.
                assert isinstance(exc.failure.error, m.Block)
                assert exc.failure.verdict.error_context.get('interrupted')
                assert not exc.failure.verdict.retryable and not exc.failure.verdict.should_fallback
            else:
                raise AssertionError('terminal failure was not classified')
            print('outer progress inference attempts:', attempts.call_count)
            assert attempts.call_count == 1
        return
    if mode == 'progress':
        client = m.Client()
        try:
            progress_controls(m, auxiliary_client, client, m.NAME, MODEL)
        finally:
            client.close()
        with auxiliary_client.aux_progress_hook(lambda *a, **kw: None), patch.object(
                m.Client, 'infer', side_effect=m.Block('unexpected Muse event')) as attempts:
            try:
                auxiliary_client.call_llm(task='moa_aggregator', **route,
                                          messages=[dict(role='user', content='local progress test')])
            except m.Block:
                pass
            else:
                raise AssertionError('no error')
            print('progress inference attempts:', attempts.call_count)
            assert attempts.call_count == 1
        return

    failures = []
    for scenario in ('invalid_event', 'deadline', 'oversize', 'success'):
        attempts, creates = [], []
        original = m.Client.create

        def dispatch(client, **options):
            creates.append(options.get('stream', False))
            return original(client, **options)

        def respond(*args, **kwargs):
            attempts.append(scenario)
            if scenario == 'success':
                return m.encode(dict(kind='final', answer='observed'))
            if scenario == 'invalid_event':
                return m.events([{'kind': 'tool_result'}], MODEL)
            if scenario == 'deadline':
                raise m.Block('Muse timeout; no replay')
            raise AssertionError('Oversized request reached inference')

        with patch.object(m.Client, 'infer', new=respond), patch.object(m.Client, 'create', new=dispatch):
            auxiliary_client.shutdown_cached_clients()
            agent = AIAgent(**route, api_mode='chat_completions', max_iterations=1,
                            fallback_model=dict(provider=m.NAME, model=m.MODELS[1]),
                            enabled_toolsets=[], quiet_mode=True, save_trajectories=False,
                            skip_context_files=True, load_soul_identity=False, skip_memory=True,
                            skip_background_review=True, checkpoints_enabled=False,
                            stream_delta_callback=lambda *_: None, run_budget_seconds=45, cwd=str(home))
            try:
                assert agent.provider == route['provider'] and agent._has_pending_fallback()
                if mode == 'moa':
                    assert agent.client.chat.completions.preset_name == PRESET
                message = 'Z' * m.MAX_PROMPT if scenario == 'oversize' else 'Offline test.'
                with patch.object(agent, '_try_activate_fallback', wraps=agent._try_activate_fallback) as fallback:
                    result = agent.run_conversation(message, system_message='Offline test. No tools.')
            finally:
                if hasattr(agent, 'close'):
                    agent.close()
        if scenario == 'success':
            assert not result.get('failed') and result.get('final_response') == 'observed'
            assert len(attempts) == len(creates) == 1 and not fallback.called
            assert mode != 'moa' or creates == [True]
            print(json.dumps(dict(scenario=scenario, route=mode, stream=creates[0],
                                  inference=1, fallback=0, response_matched=True)))
            continue
        expected = {'deadline': 'Muse timeout', 'invalid_event': 'unexpected Muse event',
                    'oversize': 'input too large'}[scenario]
        row = dict(scenario=scenario, route=mode, creates=len(creates), inference=len(attempts),
                   fallback=fallback.call_count, failed=bool(result.get('failed')),
                   expected_error=expected in str(result.get('error')))
        print(json.dumps(row), flush=True)
        if not (row['failed'] and row['expected_error'] and len(creates) == 1
                and len(attempts) == int(scenario != 'oversize') and not fallback.called):
            failures.append(scenario)
    assert not failures, failures
    blocked = classify_api_error(m.Block('sample'), provider=route['provider'], model=route['model'])
    assert not any((blocked.retryable, blocked.should_fallback, blocked.should_compress,
                    blocked.should_rotate_credential))
    assert blocked.error_context.get('hook_declines_fallback') and blocked.error_context.get('interrupted')
    # Neither text nor the legacy bridge's flag is a sufficient identity.
    other = RuntimeError('unexpected Muse event')
    other.muse_no_automatic_replay = True
    assert classify_api_error(other, provider='moa', model=PRESET).retryable
    assert classify_api_error(m.Block('sample'), provider='somewhere-else').retryable


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['moa'], ['direct'], ['progress'], ['moa-progress']):
        raise SystemExit('Use without -O: replay_check.py direct|moa|progress|moa-progress')
    with tempfile.TemporaryDirectory() as tmp:
        run(sys.argv[1], Path(tmp))
