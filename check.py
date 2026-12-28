"""Check the installed pair offline, or opt in to live cancellation and document checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
TRIAL_TIMEOUT = 225
TRIAL_GRACE = 3


def status():
    """Check the actual installed modules, not an import of this checkout."""
    import hashlib
    sys.path.insert(0, str(Path.home() / '.hermes/hermes-agent'))
    import hermes_bootstrap  # noqa: F401
    import yaml
    from hermes_constants import get_default_hermes_root, get_hermes_home
    from providers import get_provider_profile, provider_source
    from agent.error_classifier import classify_api_error

    def check(ok, message):
        if not ok:
            raise RuntimeError(message)

    def inventory(root):
        check(root.is_dir() and not root.is_symlink(), 'missing or linked plugin directory')
        files = {}
        for file in root.rglob('*'):
            check(not file.is_symlink(), 'linked plugin file')
            if file.suffix in ('.py', '.yaml', '.yml'):
                files[file.relative_to(root)] = file.read_bytes()
        check({Path('plugin.yaml'), Path('__init__.py')} <= files.keys(), 'incomplete plugin package')
        return files

    def compare(src, dest):
        check(inventory(src) == inventory(dest), 'installed files differ')

    installed = get_hermes_home() / 'plugins'
    check(not (installed / 'muse-code').exists(), 'duplicate flat provider installation')
    compare(ROOT / 'muse_code_guard', installed / 'muse-code-guard')
    compare(ROOT / 'muse_code', installed / 'model-providers/muse-code')
    profile = get_provider_profile('muse-code')
    check(profile is not None and provider_source('muse-code') == 'user', 'missing user provider')
    provider = sys.modules[type(profile).__module__]
    directory = Path(provider.__file__).resolve().parent
    # On this Hermes revision a user provider executes from a frozen copy,
    # NOT directly from the installed folder. Verify both copies independently.
    snapshot_root = get_default_hermes_root().resolve() / 'runtime/provider-plugins'
    check(directory.is_relative_to(snapshot_root) and directory.name == 'muse-code',
          'unexpected provider source')
    compare(ROOT / 'muse_code', directory)
    for package in ('muse_code', 'muse_code_guard'):
        version = yaml.safe_load((ROOT / package / 'plugin.yaml').read_text())['version']
        check(profile.base_url == f'exec://muse-code/{version}', 'release versions differ')
    with provider.BIN.open('rb') as binary:
        check(hashlib.file_digest(binary, 'sha256').hexdigest() == provider.PIN, 'unqualified binary')
    for route in ('moa', 'muse-code'):
        failure = classify_api_error(provider.Block('offline probe'), provider=route)
        check(not any((failure.retryable, failure.should_fallback, failure.should_compress,
                       failure.should_rotate_credential)) and failure.error_context.get('interrupted')
              and failure.error_context.get('hook_declines_fallback'), 'missing terminal abort policy: ' + route)
    print(json.dumps(dict(provider=profile.base_url, guard=True, binary_verified=True,
                          context_hint=profile.get_model_context_length(provider.MODELS[0]))))


def cancel():
    sys.path.insert(0, str(ROOT))
    from normal_test import m
    from hermes_cli.config import load_config
    m.require(not load_config().get('fallback_model'), 'live check requires a route without fallbacks')
    client = m.Client(timeout=12)
    with ThreadPoolExecutor(1) as pool:
        try:
            task = pool.submit(client.create, model=m.MODELS[0], messages=[dict(role='user', content='Say hello')])
            deadline = time.monotonic() + 5
            while not task.done() and time.monotonic() < deadline:
                active = client.active
                if active:
                    break
                time.sleep(.02)
            else:
                raise RuntimeError('did not observe a running process')
            child, = active
            m.require(client.cancel(), 'request was not cancellable')
            try:
                task.result(timeout=6)
            except m.Block as exc:
                m.require('cancelled' in str(exc), 'unexpected failure during cancellation')
            else:
                raise RuntimeError('request finished without cancellation')
            m.require(not client.active and not client.is_closed and child.poll() is not None,
                      'process cleanup or client reuse failed')
        finally:
            client.close()
    print('cancellation: child reaped; client remained usable')


def _run_trial(lane, data, deadline, stop):
    command = [str(ROOT / 'muse-chat'), lane]
    if stop and stop():
        raise InterruptedError('pair interrupted')
    runner = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, start_new_session=True,
                              env={**os.environ, '_MUSE_MOA_TRIAL_DEADLINE': str(deadline),
                                   '_MUSE_MOA_TRIAL_PARENT': str(os.getpid())})
    # The runner gets the first chance to cancel and reap its separate Muse
    # group. Avoid Popen.__exit__'s unbounded wait or draining inherited pipes.
    with runner.stdin, runner.stdout, runner.stderr:
        try:
            payload = json.dumps(data)
            hard_stop = deadline + TRIAL_GRACE
            while True:
                now = time.monotonic()
                if stop and stop():
                    # Only the thread owning this runner ever signals or reaps it.
                    runner.terminate()
                    hard_stop = min(hard_stop, now + TRIAL_GRACE)
                    stop = None
                remaining = hard_stop - now
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, TRIAL_TIMEOUT)
                try:
                    output, errors = runner.communicate(payload, timeout=min(.1, remaining) if stop else remaining)
                    break
                except subprocess.TimeoutExpired:
                    payload = None  # Resume the same pipes; never resend stdin.
        finally:
            if runner.returncode is None:
                # Only this direct child is ours. SIGKILL cannot guarantee
                # cleanup of a worker if its owner never gets to unwind.
                runner.kill()
                try:
                    runner.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    threading.Thread(target=runner.wait, daemon=True, name='trial-reap').start()
    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(command, TRIAL_TIMEOUT)
    if runner.returncode:
        raise subprocess.CalledProcessError(runner.returncode, command, output, errors)
    return json.loads(output)


def trial(lane, stop=None):
    tag = secrets.token_hex(8)
    data = dict(task='Give only the token from record release. Do not request any other record.',
                documents={'release': tag, 'unused': secrets.token_hex(8)})
    started = time.monotonic()
    row = _run_trial(lane, data, started + TRIAL_TIMEOUT, stop)
    return dict(actor=row['actor'], ok=row['read'] == ['release'] and row['answer'].strip() == tag,
                start=started, end=time.monotonic())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='verify installed files and retry guard without sending a request')
    commands.add_parser('cancel')
    pair = commands.add_parser('pair')
    pair.add_argument('lanes', nargs=2, choices=['ops', 'spark', 'wonder'])
    opts = parser.parse_args()
    if opts.command == 'status':
        try:
            status()
        except (RuntimeError, OSError) as exc:
            print('Installation not verified:', str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__,
                  file=sys.stderr)
            return 1
        return 0
    if opts.command == 'cancel':
        cancel()
        return 0
    signalled = None

    def interrupt(number, frame):
        nonlocal signalled
        signalled = number  # No I/O, locks or exceptions in a signal handler.

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with ThreadPoolExecutor(2) as workers:
            jobs = [workers.submit(trial, lane, lambda: signalled) for lane in opts.lanes]
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    if signalled:
        return 128 + signalled
    rows = [job.result() for job in jobs]
    overlap = max(r['start'] for r in rows) < min(r['end'] for r in rows)
    print(json.dumps(dict(trials=rows, overlap=overlap)))
    return int(not (overlap and all(r['ok'] for r in rows)))


if __name__ == '__main__':
    raise SystemExit(main())
