"""Bounded POSIX transport. Only the request owner touches the child's descriptors."""
from contextlib import closing
import hashlib
import os
from pathlib import Path
import select
import selectors
import signal
import subprocess
import tempfile
import threading
import time

from hermes_constants import get_hermes_home
from hermes_sdk.providers import interrupted

from .errors import Block, require

MAX_OUTPUT = 4_000_000
POLL = 0.05
REAP_GRACE = 1.0


class Request:
    def __init__(self, seconds, cancel_event):
        self.owner = threading.get_ident()
        self.finished = threading.Event()
        self.deadline = time.monotonic() + seconds
        require(cancel_event is None or isinstance(cancel_event, threading.Event), 'invalid cancel event')
        self.cancelled = threading.Event()
        self.external_cancel = cancel_event
        self.child = None

    def remaining(self):
        cancelled = self.cancelled.is_set() or interrupted() or (
            self.external_cancel is not None and self.external_cancel.is_set())
        require(not cancelled, 'Muse cancelled; no replay')
        remaining = self.deadline - time.monotonic()
        require(remaining > 0, 'Muse timeout; no replay')
        return remaining


def wait_for_exit(child, request):
    """Observe leader exit without reaping it (which would release the PID)."""
    if hasattr(select, 'kqueue'):
        with closing(select.kqueue()) as queue:
            event = select.kevent(child.pid, filter=select.KQ_FILTER_PROC,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                                  fflags=select.KQ_NOTE_EXIT)
            try:
                queue.control([event], 0, 0)
            except ProcessLookupError:
                # Darwin may return ESRCH when the leader already exited.
                return
            while not queue.control(None, 1, min(POLL, request.remaining())):
                pass
    elif hasattr(os, 'waitid'):
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while os.waitid(os.P_PID, child.pid, flags) is None:
            time.sleep(min(POLL, request.remaining()))
    else:
        raise Block('Cannot safely observe Muse process exit on this platform')


def collect(child, request):
    """Read at most the cap plus one sentinel byte. EOF isn't a process exit."""
    data = bytearray()
    fd = child.stdout.fileno()
    os.set_blocking(fd, False)
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            if not selector.select(min(POLL, request.remaining())):
                continue
            try:
                chunk = os.read(fd, min(65536, MAX_OUTPUT - len(data) + 1))
            except BlockingIOError:
                continue
            if not chunk:
                break
            require(len(data) + len(chunk) <= MAX_OUTPUT, 'Muse output limit exceeded')
            data.extend(chunk)
    wait_for_exit(child, request)
    request.remaining()
    return data


def cleanup(child):
    # The group is created by start_new_session. Only this owner reaps the
    # leader: while it is unreaped its ID cannot be reused by another group.
    try:
        if child.returncode is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The whole group has already exited.
            except OSError:
                child.kill()
    finally:
        try:
            child.stdout.close()
        finally:
            if child.returncode is None:
                try:
                    child.wait(timeout=REAP_GRACE)
                except subprocess.TimeoutExpired as exc:
                    # Rare kernel-level delay: retain ownership until wait completes
                    # without turning the caller's deadline into an indefinite wait.
                    threading.Thread(target=child.wait, daemon=True, name='muse-reap').start()
                    raise Block('Muse cleanup pending; no replay') from exc


def invoke(request, binary, pin, flags, model, prompt, schema):
    request.remaining()
    with binary.open('rb') as fp:
        require(hashlib.file_digest(fp, 'sha256').hexdigest() == pin, 'unqualified Muse binary')
    request.remaining()
    scratch = get_hermes_home() / 'cache/scratch'
    scratch.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as td:
        base = Path(td)
        work = base / 'workspace'
        work.mkdir(mode=0o700)
        (base / 'schema').write_text(schema, encoding='utf-8')
        (base / 'prompt').write_text(prompt, encoding='utf-8')
        env = {'PATH': '/usr/bin:/bin', 'HOME': str(Path.home()), 'TMPDIR': td, 'LANG': 'en_US.UTF-8'}
        argv = [str(binary), 'exec', '--provider', 'meta', '--model', model, '--json', *flags,
                '--workspace', str(work), '--output-schema', str(base / 'schema'),
                '--prompt-file', str(base / 'prompt')]
        request.remaining()
        child = subprocess.Popen(argv, cwd=work, env=env, start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, bufsize=0)
        try:
            request.child = child
            raw = collect(child, request)
        finally:
            try:
                cleanup(child)
            finally:
                request.child = None
        require(child.returncode == 0 and not any(work.iterdir()), 'Muse failed or changed workspace')
        return raw
