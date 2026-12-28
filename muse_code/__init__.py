"""Muse Code actor/advisor. The host alone authorizes and executes tools."""
import math
from pathlib import Path
import secrets
import threading
import time
from types import SimpleNamespace as NS

from openai.types.chat import ChatCompletion, ChatCompletionChunk
from providers import register_provider
from providers.base import ProviderProfile

from .errors import Block, require
from .process import POLL, REAP_GRACE, Request, invoke
from .prompt import CONTEXT_HINT, MAX_PROMPT, render
from .protocol import (
    SAFE, Validator, catalog, decode, encode, events, loads, matches, payloads, response_schema, validate,
)

NAME = 'muse-code'
# This local process URI is part of Hermes's auxiliary-client cache key.
# Version it with the manifest so a reload cannot reuse a previous adapter
# once the MoA slot refreshes. It is never used as a network endpoint.
VERSION = '0.6.1'
BASE = f'exec://{NAME}/{VERSION}'
MODELS = ('muse-ember-1.1', 'muse-spark-1.3', 'muse-wonder-full-1.0')
BIN = Path.home() / '.local/bin/muse-bin-1.5.5-R11585.1'
PIN = '5912277c370f588216b182d2df9b747cf0cfe019cb68d4b3ea5b4a4642bde272'
FLAGS = (
    '--preset', 'empty', '--permission-profile', ':read-only', '--no-session-log',
    '--contributor-mode', 'off',
    '--disable-shell', '--disable-write', '--disable-web-tools', '--disable-reminders',
    '--disable-request-user-input', '--no-foreign-personal-context', '--max-model-steps', '1',
)


def request_seconds(timeout):
    """Resolve the numeric or HTTPX read timeout before starting a process."""
    value = getattr(timeout, 'read', timeout)
    if value is None:
        return 100
    require((type(value) is int or (type(value) is float and math.isfinite(value))) and value > 0, 'invalid timeout')
    return min(value, 120)


class Client:
    SUPPORTS_HERMES_TOOL_CALLS = True
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, timeout=None, **kwargs):
        self.api_key = NAME
        self.base_url = BASE
        self.is_closed = False
        self.chat = NS(completions=NS(create=self.create))
        self.lock = threading.Lock()
        self._timeout = request_seconds(timeout)
        self._requests = set()

    @property
    def active(self):
        with self.lock:
            return tuple(child for r in self._requests if (child := r.child) is not None)

    def close(self):
        owner = threading.get_ident()
        with self.lock:
            already_closing = self.is_closed
            self.is_closed = True
            pending = tuple(self._requests)
            for request in pending:
                request.cancelled.set()
        # Let owners close their descriptors, never wait while holding the lock,
        # and never wait on a same-thread request (including reentrant close).
        # If two owners close together, the second must unwind rather than
        # wait for the first while the first is waiting on it.
        if already_closing and any(r.owner == owner for r in pending):
            return
        deadline = time.monotonic() + REAP_GRACE + 2 * POLL
        for request in pending:
            if request.owner != owner:
                request.finished.wait(max(0, deadline - time.monotonic()))

    def cancel(self):
        """Hermes's single-request interrupt. Shared callers use their own Event."""
        with self.lock:
            if len(self._requests) != 1:
                return False
            next(iter(self._requests)).cancelled.set()
            return True

    def infer(self, model, prompt, offer, request):
        schema = dict(type='object', additionalProperties=False, required=['kind', 'answer'],
                      properties=dict(kind=dict(type='string', enum=offer),
                                      answer=dict(type='string')))
        raw = invoke(request, BIN, PIN, FLAGS, model, prompt, encode(schema))
        return events(payloads(raw), model, request=request)

    def create(self, *, model, messages, tools=None, stream=False, tool_choice=None,
               timeout=None, response_format=None, cancel_event=None, **kw):
        request = Request(self._timeout if timeout is None else request_seconds(timeout), cancel_event)
        request.remaining()
        with self.lock:
            require(not self.is_closed, 'closed')
            self._requests.add(request)
        try:
            result = self._create(request, model, messages, tools, stream, tool_choice, response_format, kw)
        except Block:
            raise
        except OSError as exc:
            raise Block('Muse process I/O failed; no replay') from exc
        finally:
            with self.lock:
                self._requests.discard(request)
                request.finished.set()
        request.remaining()
        return result

    def _create(self, request, model, messages, tools, stream, tool_choice, response_format, kw):
        count = kw.get('n', 1)
        if stream is None:
            stream = False
        require(not self.is_closed and model in MODELS and type(stream) is bool
                and (count is None or (type(count) is int and count == 1)), 'unsupported request')
        validate(messages)
        menu = catalog(tools, tool_choice)
        strict = tool_choice == 'required' or isinstance(tool_choice, dict)
        fmt, schema = response_schema(response_format)
        if schema is not None:
            # Use the same validated snapshot both on the wire and on return.
            definition = dict(response_format['json_schema'], schema=schema)
            response_format = dict(response_format, json_schema=definition)
        prompt = render(messages, menu, response_format, strict)
        offer = list(menu) if strict else [*menu, 'final']
        name, value = decode(self.infer(model, prompt, offer, request), menu)
        request.remaining()
        require(not self.is_closed, 'cancelled')
        msg = dict(role='assistant', content=None)
        if name == 'final':
            require(not strict, 'required proposal missing')
            if fmt == 'json_object':
                require(type(loads(value)) is dict, 'not JSON object')
            if fmt == 'json_schema':
                require(matches(schema, loads(value)), 'response schema')
            msg['content'] = value
            finish = 'stop'
        else:
            finish = 'tool_calls'
            function = dict(name=name, arguments=encode(value))
            msg['tool_calls'] = [dict(id='call_' + secrets.token_hex(16), type='function', function=function)]
        fields = dict(id='chatcmpl-' + secrets.token_hex(12), created=int(time.time()), model=model)
        if stream:
            # Never release partial arguments: all event and schema checks are complete.
            if 'tool_calls' in msg:
                msg['tool_calls'][0]['index'] = 0
            chunk = ChatCompletionChunk(**fields, object='chat.completion.chunk',
                                        choices=[dict(index=0, delta=msg, finish_reason=finish)])
            return BufferedStream(chunk, request, self)
        return ChatCompletion(**fields, object='chat.completion',
                              choices=[dict(index=0, message=msg, finish_reason=finish)])


class BufferedStream:
    """One validated chunk; no background producer or subprocess remains."""

    def __init__(self, chunk, request, client):
        self._chunk = chunk
        self._request = request
        self._client = client
        self._lock = threading.Lock()

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._chunk is None:
                raise StopIteration
            chunk, self._chunk = self._chunk, None
            self._request.remaining()
            require(not self._client.is_closed, 'closed')
            return chunk

    def close(self):
        with self._lock:
            self._chunk = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Profile(ProviderProfile):
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def create_client(self, **kwargs):
        return Client(**kwargs)

    def get_model_context_length(self, model):
        return CONTEXT_HINT if model in MODELS else None


def classify(error, **kwargs):
    if getattr(type(error), 'hermes_muse_moa_abort', None) != 'muse-moa/v1':
        return None
    # A local abort is terminal even if Hermes is negotiating stream support.
    # Without the abort hint the progress path resends once without streaming.
    return dict(reason='format_error', retryable=False, should_fallback=False,
                should_rotate_credential=False, should_compress=False,
                error_context={'interrupted': True, 'muse_no_automatic_replay': True})


profile = Profile(
    name=NAME, display_name='Muse Code', description='Muse models through the Muse Code CLI',
    env_vars=(), base_url=BASE, auth_type='external_process', api_mode='chat_completions',
    supports_vision=False, default_max_tokens=4096, process_command=str(BIN), process_args=('exec',),
    fallback_models=MODELS, classify_api_error=classify,
)
register_provider(profile)


def register(ctx):
    """Model providers register on import; lifecycle hooks live in muse_code_guard."""
