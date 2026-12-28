"""Offline diagnostics tests: never incur a model call."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from normal_test import m
from protocol_test import TOOL
from tools.registry import registry
import check


def local_runner():
    """Real one-shot entry point, MoA and transport; no route resolution or model calls."""
    from agent import moa_loop as moa
    from hermes_sdk.providers import interrupted
    from process_test import fixture

    home = Path(os.environ['HERMES_HOME'])
    lane = sys.argv[1]

    def note(text):
        with (home / lane).open('a') as log:
            print(text, file=log)

    def runtime(slot):
        url = m.BASE if slot['provider'] == m.NAME else 'https://api.z.ai/coding/test'
        return dict(slot, base_url=url)

    def advise(slot, *args, **kwargs):
        note('advisor')
        text = '[failed: local fixture]' if lane == 'spark' else 'local advice'
        return moa._placeholder_output(slot, text)

    def actor(**kwargs):
        note('actor')
        if (home / 'complete-both').exists() or (lane == 'wonder' and not (home / 'hold-both').exists()):
            receipts = [msg['content'] for msg in kwargs['messages'] if msg['role'] == 'tool']
            decision = (dict(kind='final', answer=json.loads(receipts[0])['release']) if receipts else
                        dict(kind='read_file', answer='{"path":"release"}'))
            with patch.object(m.Client, 'infer', return_value=m.encode(decision)):
                return m.Client().create(**kwargs)
        with fixture(worker) as (children, _):
            try:
                return m.Client().create(**kwargs)
            finally:
                # Observe the owner's cleanup *before* fixture() does its own teardown.
                for child in children:
                    note(f'exit={child.returncode} closed={child.stdout.closed}')

    # Self-limiting even if the runner is killed without executing any finally.
    worker = f'''import os, signal
signal.alarm(35)
assert os.getsid(0) == os.getpgrp() == os.getpid()
with open({str(home / lane)!r}, 'a') as log:
    print('separate worker', file=log)
signal.pause()
'''
    with patch('hermes_cli.config.load_config', return_value={}), \
            patch.object(moa, '_slot_runtime', runtime), patch.object(moa, '_run_reference', advise), \
            patch.object(moa, 'call_llm', actor), ThreadPoolExecutor(1) as observer:
        try:
            runpy.run_path(str(ROOT / 'ask.py'), run_name='__main__')
        finally:
            note(f'owner={interrupted()} other={observer.submit(interrupted).result(timeout=1)}')


class Paired(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(check, 'ROOT', self.home))

    def launcher(self, *args):
        launcher = self.home / 'muse-chat'
        command = [sys.executable, '-I', '-B', *args]
        launcher.write_text('#!/bin/sh\nexport HERMES_HOME=' + shlex.quote(str(self.home)) +
                            '\nexec ' + shlex.join(command) + ' "$1"\n')
        launcher.chmod(0o700)

    def test_timeout_reaps_separate_worker_and_spares_other_trial(self):
        self.launcher(str(ROOT / 'diagnostics_test.py'), '--runner')
        original = os.environ.get('_MUSE_MOA_TRIAL_DEADLINE')
        # Two concurrent cold Hermes imports can take more than seven seconds.
        # Leave headroom for initialization; the worker's own alarm is later.
        with patch.object(check, 'TRIAL_TIMEOUT', 20), ThreadPoolExecutor(2) as pool:
            slow, normal = [pool.submit(check.trial, lane) for lane in ('ops', 'wonder')]
            with self.assertRaises(subprocess.TimeoutExpired):
                slow.result(timeout=27)
            row = normal.result(timeout=27)
        self.assertTrue(row['ok'])
        self.assertEqual(row['actor'], m.MODELS[2])
        self.assertEqual(os.environ.get('_MUSE_MOA_TRIAL_DEADLINE'), original)
        self.assertEqual((self.home / 'wonder').read_text().splitlines(), [
            'advisor', 'actor', 'actor', 'owner=False other=False',
        ])
        self.assertEqual((self.home / 'ops').read_text().splitlines(), [
            'advisor', 'actor', 'separate worker', f'exit={-signal.SIGKILL} closed=True',
            'owner=True other=False',
        ])

    def test_pair_cli_normal_exit_reports_both_tags_and_overlap(self):
        self.launcher(str(ROOT / 'diagnostics_test.py'), '--runner')
        (self.home / 'complete-both').touch()
        program = self.home / 'check.py'
        shutil.copyfile(ROOT / 'check.py', program)
        proc = subprocess.run([sys.executable, '-I', '-B', program, 'pair', 'ops', 'wonder'],
                              text=True, capture_output=True, timeout=65, check=True)
        output = json.loads(proc.stdout)
        first, second = output['trials']
        self.assertTrue(output['overlap'] and first['ok'] and second['ok'])
        self.assertEqual((first['actor'], second['actor']), (m.MODELS[0], m.MODELS[2]))
        self.assertLess(max(first['start'], second['start']), min(first['end'], second['end']))
        for lane in ('ops', 'wonder'):
            self.assertEqual((self.home / lane).read_text().splitlines(), [
                'advisor', 'actor', 'actor', 'owner=False other=False',
            ])

    def test_standalone_sigterm_stops_separate_worker(self):
        self.launcher(str(ROOT / 'diagnostics_test.py'), '--runner')
        env = os.environ.copy()
        env.pop('_MUSE_MOA_TRIAL_DEADLINE', None)
        env.pop('_MUSE_MOA_TRIAL_PARENT', None)
        log = self.home / 'ops'
        with subprocess.Popen([self.home / 'muse-chat', 'ops'], env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                proc.stdin.write(json.dumps(dict(task='test', documents={'release': 'document'})))
                proc.stdin.close()
                until = time.monotonic() + 45
                while not log.exists() or 'separate worker' not in log.read_text():
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), until, 'worker did not start')
                    time.sleep(.03)
                proc.terminate()
                self.assertEqual(proc.wait(timeout=7), 1)
                self.assertFalse(proc.stdout.read().strip())
                self.assertIn('cancelled', proc.stderr.read())
                self.assertIn(f'exit={-signal.SIGKILL} closed=True', log.read_text())
                self.assertFalse(list((self.home / 'cache/scratch').rglob('prompt')))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)

    def test_parent_only_interrupt_stops_both_active_runners(self):
        self.launcher(str(ROOT / 'diagnostics_test.py'), '--runner')
        (self.home / 'hold-both').touch()
        program = self.home / 'check.py'
        shutil.copyfile(ROOT / 'check.py', program)
        lanes = ('ops', 'wonder')
        proc = subprocess.Popen([sys.executable, '-I', '-B', str(program), 'pair', *lanes],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            limit = time.monotonic() + 25
            while not all((self.home / lane).is_file() and 'separate worker' in
                          (self.home / lane).read_text() for lane in lanes):
                self.assertIsNone(proc.poll(), 'diagnostic exited before starting both workers')
                self.assertLess(time.monotonic(), limit, 'workers did not start')
                time.sleep(.03)
            proc.send_signal(signal.SIGINT)  # Only the coordinator, not its process group.
            try:
                self.assertEqual(proc.wait(timeout=6), 128 + signal.SIGINT)
            except subprocess.TimeoutExpired:
                self.fail('parent-only interrupt did not propagate to the trial runners')
            for lane in lanes:
                log = (self.home / lane).read_text().splitlines()
                self.assertEqual(log.count('actor'), 1)
                self.assertIn(f'exit={-signal.SIGKILL} closed=True', log)
                self.assertIn('owner=True other=False', log)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)

    def test_advisor_error_stops_without_actor_or_timeout(self):
        self.launcher(str(ROOT / 'diagnostics_test.py'), '--runner')
        with self.assertRaises(subprocess.CalledProcessError) as exc:
            check.trial('spark')
        self.assertEqual(exc.exception.returncode, 1)
        self.assertIn('advisor failed', exc.exception.stderr)
        self.assertEqual((self.home / 'spark').read_text().splitlines(), ['advisor', 'owner=False other=False'])

    def test_unresponsive_runner_gets_bounded_grace_and_reap(self):
        self.launcher('-c', 'import signal; signal.alarm(5); signal.pause()')
        waits = []

        class Observed(subprocess.Popen):
            def wait(self, timeout=None):
                if self.returncode is None:
                    waits.append((self, timeout))
                return super().wait(timeout=timeout)

        start = time.monotonic()
        with patch.object(subprocess, 'Popen', Observed), patch.object(check, 'TRIAL_TIMEOUT', .4), \
                patch.object(check, 'TRIAL_GRACE', .2), self.assertRaises(subprocess.TimeoutExpired) as exc:
            check.trial('ops')
        elapsed = time.monotonic() - start
        self.assertGreaterEqual(elapsed, .59)
        self.assertLess(elapsed, 3)
        runner, = {proc for proc, _ in waits}
        self.assertEqual(runner.returncode, -signal.SIGKILL)
        self.assertTrue(all(pipe.closed for pipe in (runner.stdin, runner.stdout, runner.stderr)))
        self.assertTrue(all(timeout is not None for _, timeout in waits), 'unbounded wait for runner')
        self.assertEqual(exc.exception.timeout, .4)


class Diagnostics(unittest.TestCase):
    def run_offline(self, tools):
        out = io.StringIO()
        with redirect_stdout(out), patch.object(sys, 'argv', ['cap.py', 'offline']), \
                patch.object(registry, 'get_definitions', return_value=tools), \
                patch.object(m.Client, 'infer', side_effect=AssertionError('no inference')):
            with self.assertRaises(SystemExit) as stopped:
                runpy.run_path(str(ROOT / 'cap.py'), run_name='__main__')
        return stopped.exception.code or 0, out.getvalue()

    def test_offline_check_must_fail_on_invalid_catalog(self):
        huge = dict(type='function', function=dict(name='huge', description='x' * m.MAX_PROMPT))
        for case in ([], [TOOL, TOOL], [dict(type='function', function=dict(name='bad',
                      parameters={'type': 'array'}))], [None], [TOOL, huge]):
            with self.subTest(size=len(case)):
                rc, _ = self.run_offline(case)
                self.assertNotEqual(rc, 0)

    def test_offline_check_counts_bytes_and_reserves_message_room(self):
        tools = [dict(type='function', function=dict(TOOL['function'], description='é😀'))]
        rc, text = self.run_offline(tools)
        self.assertEqual(rc, 0)
        info = json.loads(text)
        self.assertEqual(info['functions'], 1)
        self.assertEqual(info['catalog_bytes'], len(m.encode(tools).encode()))
        self.assertEqual(info['framing_bytes'] + info['remaining_ascii_bytes'], m.MAX_PROMPT)
        self.assertEqual(info['failures'], [])

    def test_status_rejects_untracked_files_and_shadow_installations(self):
        import check
        for extra in ('model-providers/muse-code/old.py', 'muse-code-guard/nested/extra.yaml',
                      'muse-code-guard/old.py', 'muse-code/plugin.yaml'):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                plugins = home / 'plugins'
                shutil.copytree(ROOT / 'muse_code', plugins / 'model-providers/muse-code')
                shutil.copytree(ROOT / 'muse_code_guard', plugins / 'muse-code-guard')
                leftover = plugins / extra
                leftover.parent.mkdir(parents=True, exist_ok=True)
                leftover.touch()
                with patch('hermes_constants.get_hermes_home', return_value=home), \
                        patch('providers.get_provider_profile', side_effect=AssertionError('must reject before import')):
                    with self.assertRaisesRegex(RuntimeError, 'files differ|duplicate'):
                        check.status()

    def test_import_never_reads_cli_options_or_spends_quota(self):
        with patch.object(sys, 'argv', ['unrelated']), \
                patch.object(m.Client, 'infer', side_effect=AssertionError('no inference')):
            for name in ('cap.py', 'check.py'):
                with self.subTest(name=name):
                    runpy.run_path(str(ROOT / name), run_name='diagnostic_import')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--runner']:
        del sys.argv[1]
        local_runner()
    else:
        unittest.main()
