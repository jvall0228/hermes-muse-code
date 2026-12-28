"""Real local children with a test-only argv replacement. No CLI or network."""
import concurrent.futures
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normal_test import m


LAUNCH = subprocess.Popen
BLOCK = 'import time; time.sleep(5)'
KW = dict(model=m.MODELS[0], messages=[dict(role='user', content='Local child fixture.')])


def events(answer='ready'):
    rows = [dict(kind='run_model_configured', model_id=m.MODELS[0], provider_id='meta',
                 command_id='test'),
            dict(kind='run_terminal', command_id='test', terminal='completed',
                 text=m.encode(dict(kind='final', answer=answer)))]
    rows.insert(1, dict(kind='run_usage', command_id='test', calls=1, completed_calls=1,
                        failed_calls=0, cancelled_calls=0, models=[dict(model=m.MODELS[0], calls=1)]))
    types = ('run.model.configured', 'run.usage', 'run.terminal.completed')
    return '\n'.join(m.encode(dict(payload=row, payload_type=tag)) for row, tag in zip(rows, types))


@contextmanager
def fixture(code, **options):
    """Give the real client a local Python child; the CLI pin is checked on this interpreter."""
    import hashlib
    children = []
    started = threading.Event()
    executable = Path(sys.executable).resolve()
    with executable.open('rb') as fp:
        pin = hashlib.file_digest(fp, 'sha256').hexdigest()

    def launch(argv, **kwargs):
        if argv[0] != str(executable) or argv[1] != 'exec':
            raise AssertionError('unexpected launch')
        if options.get('on_spawn'):
            options['on_spawn'](argv, kwargs)
        child = LAUNCH([str(executable), '-I', '-B', '-c', code], **kwargs)
        children.append(child)
        started.set()
        return child

    try:
        with patch.object(m, 'BIN', executable), patch.object(m, 'PIN', pin), \
                patch.object(subprocess, 'Popen', new=launch):
            yield children, started
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=2)
            if child.stdout:
                child.stdout.close()


class ProcessTest(unittest.TestCase):
    def setUp(self):
        self.client = m.Client()
        self.addCleanup(self.client.close)

    def check_reaped(self, children):
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll(), 'still running after rejection')
        self.assertTrue(children[0].stdout.closed)
        self.assertFalse(self.client.active)

    def test_cancel_does_not_close_cached_client(self):
        with fixture(BLOCK) as (children, started), concurrent.futures.ThreadPoolExecutor(1) as pool:
            task = pool.submit(self.client.create, **KW, timeout=2)
            self.assertTrue(started.wait(1.5))
            self.client.cancel()
            with self.assertRaisesRegex(m.Block, 'cancelled'):
                task.result(timeout=1)
            self.check_reaped(children)
        self.assertFalse(self.client.is_closed)
        with fixture('print(' + repr(events()) + ')'):
            self.assertEqual(self.client.create(**KW).choices[0].message.content, 'ready')

    def test_cancel_is_scoped_during_concurrency(self):
        one, two = threading.Event(), threading.Event()
        launched = threading.Barrier(3)
        code = 'import time; time.sleep(.55); print(' + repr(events('sibling')) + ')'
        with fixture(code, on_spawn=lambda *_: launched.wait(timeout=2)) as (children, _), \
                concurrent.futures.ThreadPoolExecutor(2) as pool:
            a, b = [pool.submit(self.client.create, **KW, timeout=3, cancel_event=token)
                    for token in (one, two)]
            launched.wait(timeout=2)
            self.assertFalse(self.client.cancel(), 'cannot choose on behalf of the caller')
            one.set()
            with self.assertRaisesRegex(m.Block, 'cancelled'):
                a.result(timeout=1)
            self.assertEqual(b.result(timeout=2).choices[0].message.content, 'sibling')
            self.assertFalse(self.client.is_closed or two.is_set())
            self.assertFalse(self.client.active)
            self.assertEqual(len(children), 2)
            self.assertTrue(all(c.poll() is not None and c.stdout.closed for c in children))

    def test_aborted_request_cannot_start_or_return_a_decision(self):
        event = threading.Event()
        event.set()
        with fixture('print(' + repr(events()) + ')') as (children, _):
            with self.assertRaisesRegex(m.Block, 'cancelled'):
                self.client.create(**KW, cancel_event=event)
            self.assertEqual(children, [])
        event.clear()
        def late(*args):
            event.set()
            return m.encode(dict(kind='final', answer='late'))
        with patch.object(self.client, 'infer', side_effect=late):
            with self.assertRaisesRegex(m.Block, 'cancelled'):
                self.client.create(**KW, cancel_event=event, stream=True)

    def test_hermes_thread_interrupt_is_honored(self):
        from tools.context import set_interrupt
        with fixture('print(' + repr(events()) + ')') as (children, _):
            set_interrupt(True)
            try:
                with self.assertRaisesRegex(m.Block, 'cancelled'):
                    self.client.create(**KW)
            finally:
                set_interrupt(False)
            self.assertEqual(children, [])

    def test_close_stops_all_and_prevents_new_work(self):
        barrier = threading.Barrier(3)
        with fixture(BLOCK, on_spawn=lambda *_: barrier.wait(timeout=2)) as (children, _), \
                concurrent.futures.ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(self.client.create, **KW, timeout=3) for _ in range(2)]
            barrier.wait(timeout=2)
            self.client.close()
            for task in tasks:
                with self.assertRaises(m.Block):
                    task.result(timeout=1.5)
            self.assertFalse(self.client.active)
            self.assertTrue(all(c.poll() is not None and c.stdout.closed for c in children))
            with self.assertRaises(m.Block):
                self.client.create(**KW)

    def test_fresh_bound_home_and_private_workspace(self):
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override
        with tempfile.TemporaryDirectory() as td:
            path = Path(td).resolve() / 'profile'
            token = set_hermes_home_override(path)
            seen = []
            try:
                def inspect_spawn(argv, kwargs):
                    folder = Path(kwargs['env']['TMPDIR']).resolve()
                    seen.append(folder)
                    self.assertEqual(folder.parent, path / 'cache/scratch')
                    self.assertEqual(folder.stat().st_mode & 0o077, 0)
                    self.assertEqual(kwargs['cwd'].resolve(), folder / 'workspace')
                    self.assertNotIn('Local child fixture.', argv)
                    self.assertEqual(set(kwargs['env']), {'HOME', 'PATH', 'LANG', 'TMPDIR'})
                    self.assertTrue(kwargs['start_new_session'])
                    self.assertEqual(argv[argv.index('--permission-profile') + 1], ':read-only')
                    self.assertEqual(argv[argv.index('--contributor-mode') + 1], 'off')
                    self.assertEqual(argv[argv.index('--max-model-steps') + 1], '1')
                    for flag in ('--disable-shell', '--disable-write', '--disable-web-tools',
                                 '--no-session-log', '--no-foreign-personal-context'):
                        self.assertIn(flag, argv)
                with fixture('print(' + repr(events()) + ')', on_spawn=inspect_spawn):
                    self.client.create(**KW)
                self.assertEqual(len(seen), 1)
                self.assertFalse(seen[0].exists())
            finally:
                reset_hermes_home_override(token)

    def test_close_waits_for_child_but_cannot_deadlock_its_owner(self):
        with fixture(BLOCK) as (children, started), concurrent.futures.ThreadPoolExecutor(1) as pool:
            task = pool.submit(self.client.create, **KW, timeout=3)
            self.assertTrue(started.wait(1.5))
            self.client.close()
            self.check_reaped(children)
            with self.assertRaises(m.Block):
                task.result(timeout=1)
        client = m.Client()
        start = time.monotonic()
        with fixture('print(' + repr(events()) + ')', on_spawn=lambda *_: client.close()):
            with self.assertRaises(m.Block):
                client.create(**KW)
        self.assertLess(time.monotonic() - start, .95)

    def test_active_excludes_reaped_handles_before_response_parsing(self):
        observed = []
        original = m.events
        def parse(*args, **kwargs):
            observed.append(self.client.active)
            return original(*args, **kwargs)
        with fixture('print(' + repr(events()) + ')'), patch.object(m, 'events', new=parse):
            self.client.create(**KW)
        self.assertEqual(observed, [()])

    def test_active_reads_each_concurrent_handle_once(self):
        # Deterministically model a worker clearing its child as the observer reads it.
        handle = object()

        class Finishing:
            @property
            def child(self):
                return next(self.values, None)

        request = Finishing()
        request.values = iter([handle])
        self.client._requests.add(request)
        try:
            self.assertEqual(self.client.active, (handle,))
            self.assertEqual(self.client.active, ())
        finally:
            self.client._requests.remove(request)

    def test_reentrant_close_waits_for_sibling(self):
        first = threading.get_ident()
        seen = []

        def close_in_owner(*args):
            if threading.get_ident() == first:
                self.client.close()
                seen.append(children[0].returncode)

        with fixture(BLOCK, on_spawn=close_in_owner) as (children, started), \
                concurrent.futures.ThreadPoolExecutor(1) as pool:
            sibling = pool.submit(self.client.create, **KW, timeout=3)
            self.assertTrue(started.wait(1.5))
            with self.assertRaises(m.Block):
                self.client.create(**KW, timeout=2)
            with self.assertRaises(m.Block):
                sibling.result(timeout=1.5)
            self.assertIsNotNone(seen[0])

    def test_pin_mismatch_prevents_launch(self):
        with fixture(BLOCK) as (children, _), patch.object(m, 'PIN', 'not-the-verified-pin'):
            with self.assertRaisesRegex(m.Block, 'unqualified'):
                self.client.create(**KW)
            self.assertEqual(children, [])

    def test_nonzero_exit_rejects_a_well_formed_completion(self):
        with fixture('print(' + repr(events()) + '); raise SystemExit(3)') as (children, _):
            with self.assertRaisesRegex(m.Block, 'Muse failed'):
                self.client.create(**KW, stream=True)
            self.check_reaped(children)

    def test_workspace_change_rejects_a_well_formed_completion(self):
        body = 'import pathlib; pathlib.Path("fixture").touch(); print(' + repr(events()) + ')'
        with fixture(body) as (children, _):
            with self.assertRaisesRegex(m.Block, 'changed workspace'):
                self.client.create(**KW, stream=True)
            self.check_reaped(children)

    def test_interrupted_output_reaps_before_forgetting(self):
        real_read = os.read
        with fixture('print("ready", flush=True); ' + BLOCK) as (children, _):
            def abort(fd, size):
                if children and fd == children[0].stdout.fileno():
                    raise InterruptedError('fixture interruption')
                return real_read(fd, size)
            with patch.object(os, 'read', new=abort):
                with self.assertRaisesRegex(m.Block, 'I/O failed'):
                    self.client.create(**KW, timeout=2)
            self.check_reaped(children)

    def test_stop_reading_as_soon_as_limit_is_crossed(self):
        writer = 'import sys; sys.stdout.buffer.write(b"a" * 5000000); sys.stdout.buffer.flush(); ' + BLOCK
        with fixture(writer) as (children, _):
            start = time.monotonic()
            with self.assertRaisesRegex(m.Block, 'output limit'):
                self.client.create(**KW, timeout=2)
            self.assertLess(time.monotonic() - start, 1.5)
            self.check_reaped(children)

    def test_inherited_writer_cannot_hold_up_timeout(self):
        # A held lease checks the actual peer lifetime, not just the Popen leader.
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            lease = Path(tmp) / 'writer.lock'
            peer = (f'import fcntl,time; f=open({str(lease)!r}, "w"); '
                    'fcntl.flock(f, fcntl.LOCK_EX); f.write("ready"); f.flush(); time.sleep(4)')
            writer = ('import subprocess, sys, time; subprocess.Popen([sys.executable, "-I", "-B", '
                      f'"-c", {peer!r}]); time.sleep(5)')
            with fixture(writer) as (children, _):
                start = time.monotonic()
                with self.assertRaisesRegex(m.Block, 'timeout'):
                    self.client.create(**KW, timeout=1)
                self.assertLess(time.monotonic() - start, 2.5)
                self.check_reaped(children)
            self.assertEqual(lease.read_text(), 'ready', 'peer did not start')
            with lease.open('r') as lock:
                until = time.monotonic() + .5
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        self.assertLess(time.monotonic(), until, 'peer still alive after group cleanup')
                        time.sleep(.01)

    def test_success_reaps_same_group_peer_that_closed_stdout(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            lease = Path(tmp) / 'peer.lock'
            peer = (f'import fcntl,time; f=open({str(lease)!r}, "w"); '
                    'fcntl.flock(f, fcntl.LOCK_EX); f.write("ready"); f.flush(); time.sleep(3)')
            leader = ('import pathlib, subprocess, sys, time; '
                      f'subprocess.Popen([sys.executable, "-I", "-B", "-c", {peer!r}], '
                      'stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL); '
                      f'p=pathlib.Path({str(lease)!r}); end=time.monotonic()+2\n'
                      'while not (p.exists() and p.read_text()):\n'
                      ' assert time.monotonic() < end\n time.sleep(.01)\n'
                      'print(' + repr(events()) + ')')
            with fixture(leader) as (children, _):
                result = self.client.create(**KW, timeout=3)
                self.assertEqual(result.choices[0].message.content, 'ready')
                self.check_reaped(children)
            with lease.open() as lock:
                until = time.monotonic() + .5
                while True:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        self.assertLess(time.monotonic(), until, 'peer survived successful leader exit')
                        time.sleep(.01)

    def test_client_default_applies_after_stdout_eof(self):
        client = m.Client(timeout=.18)
        self.addCleanup(client.close)
        with fixture('import os,time; os.close(1); time.sleep(1.1)') as (children, _):
            start = time.monotonic()
            with self.assertRaisesRegex(m.Block, 'timeout'):
                client.create(**KW)
            self.assertLess(time.monotonic() - start, .95)
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(client.active)

    def test_call_deadline_can_override_client_default(self):
        client = m.Client(timeout=.01)
        self.addCleanup(client.close)
        with fixture('import time; time.sleep(.1); print(' + repr(events()) + ')') as (children, _):
            result = client.create(**KW, timeout=2)
            self.assertEqual(result.choices[0].message.content, 'ready')
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(client.active)


if __name__ == '__main__':
    unittest.main()
