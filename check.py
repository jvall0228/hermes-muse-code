"""Check the installed pair offline, or opt in to live cancellation and document checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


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
    check(not (installed / 'muse-moa').exists(), 'duplicate flat provider installation')
    compare(ROOT / 'muse_moa_guard', installed / 'muse-moa-guard')
    compare(ROOT / 'muse_moa', installed / 'model-providers/muse-moa')
    profile = get_provider_profile('muse-moa')
    check(profile is not None and provider_source('muse-moa') == 'user', 'missing user provider')
    provider = sys.modules[type(profile).__module__]
    directory = Path(provider.__file__).resolve().parent
    # On this Hermes revision a user provider executes from a frozen copy,
    # NOT directly from the installed folder. Verify both copies independently.
    snapshot_root = get_default_hermes_root().resolve() / 'runtime/provider-plugins'
    check(directory.is_relative_to(snapshot_root) and directory.name == 'muse-moa',
          'unexpected provider source')
    compare(ROOT / 'muse_moa', directory)
    for package in ('muse_moa', 'muse_moa_guard'):
        version = yaml.safe_load((ROOT / package / 'plugin.yaml').read_text())['version']
        check(profile.base_url == f'exec://muse-moa/{version}', 'release versions differ')
    with provider.BIN.open('rb') as binary:
        check(hashlib.file_digest(binary, 'sha256').hexdigest() == provider.PIN, 'unqualified binary')
    for route in ('moa', 'muse-moa'):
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


def trial(lane):
    tag = secrets.token_hex(8)
    data = dict(task='Give only the token from record release. Do not request any other record.',
                documents={'release': tag, 'unused': secrets.token_hex(8)})
    started = time.monotonic()
    result = subprocess.run([str(ROOT / 'muse-chat'), lane], input=json.dumps(data),
                            capture_output=True, timeout=225, text=True, check=True)
    row = json.loads(result.stdout)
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
    with ThreadPoolExecutor(2) as workers:
        rows = list(workers.map(trial, opts.lanes))
    overlap = max(r['start'] for r in rows) < min(r['end'] for r in rows)
    print(json.dumps(dict(trials=rows, overlap=overlap)))
    return int(not (overlap and all(r['ok'] for r in rows)))


if __name__ == '__main__':
    raise SystemExit(main())
