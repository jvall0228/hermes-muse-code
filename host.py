"""One-shot capability ledger for the optional standalone document runner only."""
import hashlib
import json
import os
import re
import secrets
import sqlite3
import stat
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from muse_code import Block, loads, require


def utf8(text, kind):
    require(type(text) is str, f'invalid {kind}')
    try:
        return text.encode('utf-8')
    except UnicodeEncodeError:
        raise Block(f'invalid {kind} UTF-8') from None


def validate_text(text, kind, *, bounded=True):
    raw = utf8(text, kind)
    require(not bounded or len(raw) <= 6000, f'{kind} exceeds 6000 UTF-8 bytes')
    require(not re.search(r'[\r\x85\u2028\u2029]', text), f'{kind} requires LF line endings')
    require(not re.search(r'[\x00-\x08\x0b-\x1f\x7f-\x9f]', text), f'{kind} contains a control character')
    require(text.strip(), f'empty {kind}')


def digest(text):
    return hashlib.sha256(utf8(text, 'receipt')).hexdigest()


class Scope:
    def __init__(self, root, names):
        self.sid = secrets.token_hex(16)
        self.db = root / (self.sid + '.sqlite')
        self.names = tuple(names)
        require(set(self.names) <= set(self.args), 'bad grant')
        with self.tx() as db:
            db.execute('create table calls(id text primary key,name text unique,state text,hash text)')
            db.execute('create table grant_status(active integer)')
            db.execute('insert into grant_status values(1)')

    @contextmanager
    def tx(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('begin immediate')
            yield db

    def revoke(self):
        with self.tx() as db:
            db.execute('update grant_status set active=0')

    def remaining(self, db):
        require(db.execute('select active from grant_status').fetchone() == (1,), 'revoked')
        used = db.execute('select name,state from calls').fetchall()
        require(all(state == 'done' for _, state in used), 'pending')
        return tuple(name for name in self.names if (name, 'done') not in used)

    def issue(self, name, cid):
        require(type(cid) is str and re.fullmatch('call_[a-f0-9]{32}', cid), 'bad id')
        with self.tx() as db:
            require(type(name) is str and name in self.remaining(db), 'not granted')
            require(not db.execute('select 1 from calls where id=?', (cid,)).fetchone(), 'reused id')
            db.execute("insert into calls values(?,?,'issued',NULL)", (cid, name))
        # Keep the issuing scope off the model-facing transcript.
        return NS(type='function', id=cid, _scope=self.sid,
                  function=NS(name=name, arguments=json.dumps(self.args[name])))

    def transition(self, c, old, new, result=None):
        fn = getattr(c, 'function', None)
        name = getattr(fn, 'name', None)
        args = getattr(fn, 'arguments', None)
        require(getattr(c, '_scope', None) == self.sid and getattr(c, 'type', None) == 'function'
                and type(getattr(c, 'id', None)) is str and type(name) is str and name in self.names
                and type(args) is str and loads(args) == self.args[name], 'invalid call')
        with self.tx() as db:
            require(db.execute('select active from grant_status').fetchone() == (1,), 'revoked')
            require(db.execute('update calls set state=?,hash=? where id=? and name=? and state=?',
                               (new, result, c.id, name, old)).rowcount == 1, 'stale or foreign')
        return name

    def claim(self, c):
        return self.transition(c, 'issued', 'claimed')

    def finish(self, c, raw):
        self.transition(c, 'claimed', 'done', digest(raw))

    def check(self, messages, *, wire=False):
        """One task, an ordered pair per completed read, then optional exact MoA advice."""
        require(type(messages) is list and messages and all(type(m) is dict for m in messages),
                'invalid transcript')
        i = 0
        while not wire and i < len(messages) and messages[i].get('role') == 'system':
            require(set(messages[i]) == {'role', 'content'}, 'invalid system message')
            validate_text(messages[i]['content'], 'system message', bounded=False)
            i += 1
        require(i < len(messages) and messages[i] == {'role': 'user', 'content': self.task}, 'task changed')
        history = messages[i + 1:]
        if history and history[-1].get('role') == 'user':
            advice = getattr(self, 'guidance', None)
            # Advice travels as JSON, not a line-numbered snapshot. Permit
            # standard line breaks only on a validation copy; compare verbatim.
            require(type(advice) is str, 'invalid guidance')
            check_text = re.sub(r'\r\n|[\x85\u2028\u2029]', '\n', advice)
            validate_text(check_text, 'guidance', bounded=False)
            require(history[-1] == {'role': 'user', 'content': advice}, 'wrong guidance')
            history = history[:-1]

        with self.tx() as db:
            remaining = self.remaining(db)
            records = db.execute('select id,name,hash from calls order by rowid').fetchall()
            require(len(history) == 2 * len(records), 'history mismatch')
            for index, (cid, name, expected) in enumerate(records):
                request, result = history[2 * index:2 * index + 2]
                calls = request.get('tool_calls')
                require(request.get('role') == 'assistant' and request.get('content') in ('', None)
                        and set(request) <= {'role', 'content', 'tool_calls'}
                        and type(calls) is list and len(calls) == 1, 'one request required')
                call = calls[0]
                require(type(call) is dict and set(call) == {'type', 'id', 'function'}
                        and call['type'] == 'function' and call['id'] == cid, 'wrong call')
                fn = call['function']
                # Check the actual MoA transcript, or the original bound-call form, never a mix.
                tool, args = ('read_file', {'path': name}) if wire else (name, self.args[name])
                require(type(fn) is dict and set(fn) == {'name', 'arguments'} and fn['name'] == tool
                        and type(fn['arguments']) is str and loads(fn['arguments']) == args, 'wrong args')
                require(set(result) == {'role', 'tool_call_id', 'content'} and result['role'] == 'tool'
                        and result['tool_call_id'] == cid and digest(result['content']) == expected,
                        'receipt mismatch')
            return remaining


class Documents(Scope):
    """One host-created snapshot per label. No model-supplied paths."""
    def __init__(self, root, task, docs):
        validate_text(task, 'task')
        require(type(docs) is dict and len(docs) <= 4, 'up to four records')
        self.task = task
        self.docs = docs.copy()
        for label, text in self.docs.items():
            require(type(label) is str and re.fullmatch('[a-z][a-z0-9_]{0,23}', label)
                    and label not in ('final', 'fixture', 'read_file', 'terminal', 'write_file'), 'bad label')
            validate_text(text, 'record')
            # Hermes strips a leading BOM and clips long lines, even on a full read.
            require(not text.startswith('\ufeff'), 'record starts with a BOM')
            lines = text.removesuffix('\n').split('\n')
            require(len(lines) <= 120, 'record exceeds 120 lines')
            require(all(len(line) <= 2000 for line in lines), 'record line exceeds 2000 characters')

        self.args = {label: {} for label in self.docs}
        self.snapshots = {}
        try:
            # Resolve the host's private directory once, not a model-supplied path.
            root = Path(root).resolve(strict=True)
            info = root.lstat()
            require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                    and not info.st_mode & 0o077, 'private snapshot directory required')
            for label, text in self.docs.items():
                path = root / (label + '.txt')
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'wb') as f:
                    f.write(text.encode('utf-8'))
                    f.flush()
                    self.snapshots[label] = os.fstat(fd)
        except OSError:
            raise Block('cannot create private snapshot') from None
        super().__init__(root, tuple(self.docs))

    def _snapshot(self, name):
        path = self.db.parent / (name + '.txt')
        expected = self.snapshots[name]
        try:
            info = path.lstat()
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                    and os.path.samestat(info, expected) and info.st_size == expected.st_size
                    and path.resolve(strict=True) == path, 'unsafe snapshot')
        except OSError:
            raise Block('unsafe snapshot') from None
        return path

    @staticmethod
    def receipt(name, text):
        """Use the same UTF-8 JSON for the ledger digest and the actor's transcript."""
        return json.dumps({name: text}, ensure_ascii=False)

    def read(self, c):
        from tools.calls import handle_function_call
        name = self.claim(c)
        path = self._snapshot(name)
        data = loads(handle_function_call(
            'read_file', {'path': str(path), 'limit': 125}, session_id=self.sid,
            turn_id=self.sid, tool_call_id=c.id, enabled_tools=['read_file'],
        ))
        self._snapshot(name)
        require(type(data) is dict and type(data.get('content')) is str
                and 'error' not in data and 'next_offset' not in data, 'read rejected')
        flags = ('truncated', 'truncated_lines', 'not_found', 'is_binary', 'is_image', 'is_directory')
        require(all(data.get(key, False) is False for key in flags), 'incomplete or invalid read')
        lines = data['content'].split('\n')
        for key, expected in [('total_lines', len(lines)), ('file_size', self.snapshots[name].st_size)]:
            if key in data:
                require(type(data[key]) is int and data[key] == expected, 'inconsistent read metadata')
        require(all(line.startswith(f'{i}|') for i, line in enumerate(lines, 1)), 'invalid read framing')
        text = '\n'.join(line.partition('|')[2] for line in lines)
        require(text == self.docs[name].removesuffix('\n'), 'incomplete or altered read')
        self.finish(c, self.receipt(name, text))
        return text
