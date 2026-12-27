"""Offline tests for the one-shot document gate; no live inference."""
import concurrent.futures
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

D = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from normal_test import m, Normal
import ask
from host import Documents
from tools import calls


def call_id(n):
    return f'call_{n:032x}'


class Records(unittest.TestCase):
    def test_unsupported_record_rejected_before_any_snapshot(self):
        for text, reason in [
            ('s' * 2001, '2000'), ('a\n' + 'é' * 2001 + '\n', '2000'),
            ('a\n' * 120 + 'b', '120'), ('界' * 2000 + '\n', '6000'),
            ('one\rtwo', 'LF'), ('one\r\ntwo', 'LF'), ('one\x85two', 'LF'),
            ('one\u2028two', 'LF'), ('one\u2029two', 'LF'),
            ('\ufeffone', 'BOM'), ('one\ud800', 'UTF-8'),
            ('\t\n ', 'record'), (False, 'record'),
            *[('private' + c, 'control') for c in '\x00\x0b\x1b\x1f\x7f\x80\x9f'],
        ]:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory(dir=D) as td:
                root = pathlib.Path(td)
                with self.assertRaisesRegex(m.Block, reason) as caught:
                    Documents(root, 'check', {'first': 'safe', 'second': text})
                self.assertNotIn('private', str(caught.exception))
                self.assertEqual(list(root.iterdir()), [])

    def test_task_and_grants_are_validated_together(self):
        bad_labels = ['../plan', '/plan', 'Plan', 'a\n', 'a.b', 'a' * 25, '☃',
                      'final', 'fixture', 'read_file', 'terminal', 'write_file', 42]
        cases = [('check', {'first': 'ok', name: 'no'}) for name in bad_labels]
        cases.extend((text, {}) for text in [None, '', ' \t', 'a\x00b', 'a\x7fb',
                                             'a\udfff', 'é' * 3001])
        cases.extend([('check', []), ('check', dict.fromkeys('abcde', 'ok'))])
        for task, docs in cases:
            with self.subTest(task_type=type(task)), tempfile.TemporaryDirectory(dir=D) as td:
                root = pathlib.Path(td)
                with self.assertRaises(m.Block):
                    Documents(root, task, docs)
                self.assertEqual(list(root.iterdir()), [])

    def test_exact_boundaries_round_trip_through_hermes(self):
        docs = {'wide': '界' * 2000, 'lines': 'x\n' * 120,
                'plain': 'a' * 2000 + '\n', 'bars': ' \t| | \n\nend|\n\n'}
        with tempfile.TemporaryDirectory(dir=D) as td:
            gate = Documents(pathlib.Path(td), 't' * 6000, docs)
            for i, (name, text) in enumerate(docs.items()):
                self.assertEqual(gate.read(gate.issue(name, call_id(i))), text.removesuffix('\n'))


class Snapshots(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=D)))

    def test_relative_symlink_root_is_pinned_before_issue(self):
        actual = self.root / 'actual'
        actual.mkdir(mode=0o700)
        alias = self.root / 'alias'
        alias.symlink_to(actual)
        root = pathlib.Path(os.path.relpath(alias))
        gate = Documents(root, 'check', {'plan': 'one | two', 'decoy': 'unused'})
        self.assertEqual(gate.db.parent, actual.resolve())
        alias.unlink()
        alias.symlink_to(self.root)
        call = gate.issue('plan', call_id(1))
        with patch.object(calls, 'handle_function_call', wraps=calls.handle_function_call) as dispatch:
            self.assertEqual(gate.read(call), 'one | two')
            dispatch.assert_called_once_with('read_file', {'path': str(actual / 'plan.txt'), 'limit': 125},
                                             session_id=gate.sid, turn_id=gate.sid,
                                             tool_call_id=call.id, enabled_tools=['read_file'])
        self.assertEqual((actual / 'decoy.txt').read_text(), 'unused')

    def test_untrusted_root_and_preexisting_snapshot_fail_closed(self):
        public = self.root / 'public'
        public.mkdir()
        public.chmod(0o755)
        for root in (public, self.root / 'missing'):
            with self.subTest(root=root.name), self.assertRaises(m.Block):
                Documents(root, 'check', {'plan': 'one'})
        self.assertEqual(list(public.iterdir()), [])
        decoy = self.root / 'decoy'
        decoy.write_text('unchanged')
        (self.root / 'plan.txt').symlink_to(decoy)
        with self.assertRaises(m.Block):
            Documents(self.root, 'check', {'plan': 'one'})
        self.assertEqual(decoy.read_text(), 'unchanged')

    def test_snapshot_replacement_burns_claim_before_dispatch(self):
        for kind in ('missing', 'symlink', 'hardlink', 'replacement'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(dir=self.root) as td:
                root = pathlib.Path(td)
                gate = Documents(root, 'check', {'plan': 'one'})
                call = gate.issue('plan', call_id(1))
                path = root / 'plan.txt'
                moved = path.rename(root / 'moved')
                if kind == 'symlink':
                    path.symlink_to(moved)
                elif kind == 'hardlink':
                    path.hardlink_to(moved)
                elif kind == 'replacement':
                    path.write_text('one')
                with patch.object(calls, 'handle_function_call') as dispatch:
                    with self.assertRaises(m.Block):
                        gate.read(call)
                    path.unlink(missing_ok=True)
                    moved.rename(path)
                    with self.assertRaises(m.Block):
                        gate.read(call)
                    dispatch.assert_not_called()

    def test_replacement_during_dispatch_never_completes(self):
        gate = Documents(self.root, 'check', {'plan': 'one'})
        call = gate.issue('plan', call_id(1))
        original = calls.handle_function_call

        def replaced(*args, **kwargs):
            result = original(*args, **kwargs)
            path = self.root / 'plan.txt'
            path.rename(self.root / 'moved')
            path.write_text('one')
            return result

        with patch.object(calls, 'handle_function_call', side_effect=replaced) as dispatch:
            with self.assertRaises(m.Block):
                gate.read(call)
            with self.assertRaises(m.Block):
                gate.read(call)
            dispatch.assert_called_once()

    def test_invalid_or_partial_hermes_receipt_stays_claimed(self):
        framed = '1|one|a\n2|two'
        bad = [dict(content=text) for text in (
            '1|one|a', '1|one|a\n2|altered', '1|one|a\n1|two', '1|one|a\n2two',
            ' 1|one|a\n2|two', framed + '\n', framed.replace('\n', '\r\n'),
            framed.replace('\n', '\u2028'), None,
        )]
        bad.extend(dict(content=framed, **flag) for flag in [
            {'error': 'denied'}, {'truncated': True}, {'truncated_lines': True},
            {'next_offset': 3}, {'is_binary': True}, {'not_found': True},
            {'total_lines': 3}, {'file_size': 1},
        ])
        for i, result in enumerate(bad):
            with self.subTest(case=i), tempfile.TemporaryDirectory(dir=self.root) as td:
                gate = Documents(pathlib.Path(td), 'check', {'plan': 'one|a\ntwo', 'cost': '30'})
                call = gate.issue('plan', call_id(1))
                with patch.object(calls, 'handle_function_call', return_value=json.dumps(result)) as dispatch:
                    with self.assertRaises(m.Block):
                        gate.read(call)
                    with self.assertRaises(m.Block):
                        gate.read(call)
                    with self.assertRaises(m.Block):
                        gate.issue('cost', call_id(2))
                    dispatch.assert_called_once()


class History(unittest.TestCase):
    def setUp(self):
        root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=D)))
        self.gate = Documents(root, 'check', {'plan': 'one', 'cost': '30', 'decoy': 'unused'})
        self.user = dict(role='user', content='check')

    def pair(self, name, seq):
        call = self.gate.issue(name, call_id(seq))
        value = self.gate.read(call)
        request = dict(type='function', id=call.id, function=vars(call.function))
        return [dict(role='assistant', content='', tool_calls=[request]),
                dict(role='tool', tool_call_id=call.id, content=self.gate.receipt(name, value))]

    def test_only_original_task_and_exact_prepared_advice(self):
        self.gate.guidance = 'prepared advice'
        advice = dict(role='user', content=self.gate.guidance)
        system = dict(role='system', content='instructions')
        user = self.user
        self.assertEqual(self.gate.check([system, user, advice]), ('plan', 'cost', 'decoy'))
        histories = [[], [None], [advice], [dict(user, content='different')], [user, user],
                     [user, dict(advice, content='other')], [user, advice, advice],
                     [dict(system, content=False), user], [dict(system, content='a\0b'), user],
                     [user, system], [user, dict(role='assistant', content='unsolicited')],
                     [dict(user, tool_call_id=call_id(1))], [dict(user, tool_calls=[])]]
        for i, messages in enumerate(histories):
            with self.subTest(case=i), self.assertRaises(m.Block):
                self.gate.check(messages)

    def test_advisor_line_breaks_are_data_not_document_framing(self):
        for text in ('first\r\nsecond', 'a\u2028b\u2029c', 'a\x85b'):
            self.gate.guidance = text
            msg = dict(role='user', content=text)
            self.assertEqual(self.gate.check([self.user, msg], wire=True), self.gate.names)
            with self.assertRaises(m.Block):
                self.gate.check([self.user, dict(msg, content='\n'.join(text.splitlines()))], wire=True)
        for text in (None, '', ' \r\n\t', 'bad\ud800', 'bad\x00', 'bad\x1b', 'bad\x7f', 'bad\rreturn'):
            self.gate.guidance = text
            with self.assertRaises(m.Block):
                self.gate.check([self.user, dict(role='user', content=text)], wire=True)

    def test_receipts_bind_exact_order_id_arguments_and_hash(self):
        user = self.user
        a, r = self.pair('plan', 1)
        b, s = self.pair('cost', 2)
        self.assertEqual(self.gate.check([user, a, r, b, s]), ('decoy',))
        call = a['tool_calls'][0]
        bad_calls = [None, {}, dict(call, function=None), dict(call, function={}),
                     dict(call, id=call_id(2)), dict(call, extra='injected'),
                     dict(call, function=dict(name='cost', arguments='{}')),
                     dict(call, function=dict(name='plan', arguments='{"path":"decoy"}')),
                     dict(call, function=dict(name='plan', arguments=b'{}'))]
        invalid = [[b, s, a, r], [a, r, a, r], [a, r], [a], [r], [a, s, b, r],
                   [dict(a, content='injected'), r, b, s], [a, dict(r, tool_calls=[]), b, s],
                   [a, dict(r, content=r['content'] + ' '), b, s], [a, dict(r, content='\ud800'), b, s],
                   [a, dict(r, content=None), b, s], [a, dict(r, tool_call_id=call_id(3)), b, s]]
        invalid.extend([dict(a, tool_calls=[bad]), r, b, s] for bad in bad_calls)
        for i, tail in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(m.Block):
                self.gate.check([user, *tail])
        self.assertEqual(self.gate.check([user, a, r, b, s]), ('decoy',))


class Host(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=D)))
        self.gate = Documents(self.root, 'check', {'plan': 'One | two\nNext', 'cost': '30'})

    def race(self, action):
        start = threading.Barrier(8, timeout=5)

        def attempt(_):
            start.wait()
            try:
                return action()
            except m.Block:
                return None

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            accepted = [value for value in pool.map(attempt, range(8)) if value is not None]
        self.assertEqual(len(accepted), 1)
        return accepted[0]

    def test_concurrent_issue_and_claim_dispatch_once(self):
        gate = self.gate
        cid = call_id(1)
        for name, bad_id in [('../plan', cid), ('read_file', cid), ('plan', 'call_1'), ('plan', None)]:
            with self.assertRaises(m.Block):
                gate.issue(name, bad_id)
        call = self.race(lambda: gate.issue('plan', cid))
        self.assertEqual(call.id, cid)
        with patch.object(calls, 'handle_function_call', wraps=calls.handle_function_call) as dispatch:
            self.assertEqual(self.race(lambda: gate.read(call)), 'One | two\nNext')
            with self.assertRaises(m.Block):
                gate.read(call)
            with self.assertRaises(m.Block):
                gate.issue('cost', cid)
            with self.assertRaises(m.Block):
                gate.issue('plan', call_id(2))
            revoked = gate.issue('cost', call_id(2))
            gate.revoke()
            with self.assertRaises(m.Block):
                gate.read(revoked)
            dispatch.assert_called_once()

    def test_foreign_scope_rejected_even_with_matching_id_and_label(self):
        other = self.root / 'other'
        other.mkdir(mode=0o700)
        gate = Documents(other, 'different task', {'plan': 'other'})
        foreign = self.gate.issue('plan', call_id(1))
        with patch.object(calls, 'handle_function_call', wraps=calls.handle_function_call) as dispatch:
            with self.assertRaises(m.Block):
                gate.read(foreign)
            own = gate.issue('plan', foreign.id)
            with self.assertRaises(m.Block):
                gate.read(foreign)
            dispatch.assert_not_called()
            self.assertEqual(gate.read(own), 'other')
            dispatch.assert_called_once()

    def test_malformed_or_changed_grant_never_dispatches(self):
        gate = self.gate
        call = gate.issue('plan', call_id(1))
        with patch.object(calls, 'handle_function_call') as dispatch:
            with self.assertRaises(m.Block):
                gate.read(None)
            for target, key, value in [(call, 'id', []), (call, 'function', None),
                                       (call.function, 'name', 'cost'),
                                       (call.function, 'arguments', b'{}'),
                                       (call.function, 'arguments', '{"path":"cost"}')]:
                with self.subTest(key=key), patch.object(target, key, value), self.assertRaises(m.Block):
                    gate.read(call)
            dispatch.assert_not_called()

    def test_revocation_after_claim_discards_inflight_result(self):
        gate = self.gate
        call = gate.issue('plan', call_id(1))
        original = calls.handle_function_call

        def revoke_during_read(*args, **kwargs):
            with gate.tx() as db:
                self.assertEqual(db.execute('select state,hash from calls').fetchall(), [('claimed', None)])
            result = original(*args, **kwargs)
            gate.revoke()
            return result

        with patch.object(calls, 'handle_function_call', side_effect=revoke_during_read) as dispatch:
            for _ in range(2):
                with self.assertRaises(m.Block):
                    gate.read(call)
            with self.assertRaises(m.Block):
                gate.issue('cost', call_id(2))
            with self.assertRaises(m.Block):
                gate.check([dict(role='user', content='check')])
            dispatch.assert_called_once()
        with gate.tx() as db:
            self.assertEqual(db.execute('select state,hash from calls').fetchall(), [('claimed', None)])


class Runner(unittest.TestCase):
    """A scripted MoA boundary: no runtime resolution, advisors or actor calls."""
    def setUp(self):
        scratch = NS(TemporaryDirectory=lambda **kw: tempfile.TemporaryDirectory(dir=D))
        self.enterContext(patch.object(ask, 'tempfile', scratch))
        self.enterContext(patch.object(ask, 'load_config', return_value={}))
        self.enterContext(patch.object(ask, 'slot', return_value=dict(provider='zai', model='glm-5.3')))
        self.route = self.enterContext(patch.object(ask.M, '_slot_runtime', return_value={'base_url': m.BASE}))
        client = self.enterContext(patch.object(ask.M, 'MoAClient')).return_value.chat.completions
        client._ref_cache_outputs = [('zai:glm-5.3', 'advice', False)]
        client.create.side_effect = self.create
        self.actor_steps = 0
        self.arguments = '{"path":"plan"}'
        self.tamper = None
        self.docs = {'plan': 'first', 'decoy': 'unused'}

    def create(self, *, messages, **kwargs):
        if kwargs.get('_moa_prepare_only'):
            ready = [*messages, dict(role='user', content='advice')]
            if self.tamper == 'advice':
                ready[-1]['content'] = 'substituted'
            if self.tamper == 'receipt' and self.actor_steps:
                ready[-2]['content'] = '{"plan": "forged"}'
            actor = dict(provider=m.NAME, model=m.MODELS[0])
            if self.tamper == 'actor':
                actor['provider'] = 'not-the-configured-actor'
            return dict(messages=ready, guidance='advice', aggregator=actor)
        self.actor_steps += 1
        if self.actor_steps == 1:
            fn = NS(name='read_file', arguments=self.arguments)
            call = NS(type='function', id=call_id(1), function=fn)
            proposals = {0: call} if self.tamper == 'shape' else [call]
            choice = NS(finish_reason='tool_calls', message=NS(tool_calls=proposals))
        else:
            choice = NS(finish_reason='stop', message=NS(tool_calls=None, content='done'))
        return NS(model=m.MODELS[0], choices=[choice])

    def test_provider_error_from_a_frozen_copy_is_explained(self):
        class SnapshotBlock(ValueError):
            hermes_muse_moa_abort = 'muse-moa/v1'

        for kind in (SnapshotBlock, m.Block):
            self.assertEqual(ask._diagnostic(kind('unqualified Muse binary')), 'unqualified Muse binary')
        self.assertEqual(ask._diagnostic(ValueError('private data')), 'ValueError')

    def test_fresh_home_stages_documents_in_its_own_scratch(self):
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override
        with tempfile.TemporaryDirectory(dir=D) as td:
            home = pathlib.Path(td) / 'fresh'
            token = set_hermes_home_override(home)
            try:
                with patch.object(ask, 'tempfile', tempfile), patch.object(
                        calls, 'handle_function_call', wraps=calls.handle_function_call) as execute:
                    self.assertEqual(ask.ask('ops', 'check', self.docs)['read'], ['plan'])
                path = pathlib.Path(execute.call_args.args[1]['path'])
                self.assertEqual(path.parent.parent, home.resolve() / 'cache/scratch')
                self.assertFalse(path.parent.exists())
            finally:
                reset_hermes_home_override(token)

    def test_bad_choice_count_stops_before_execution(self):
        original = self.create
        def duplicate(**kwargs):
            response = original(**kwargs)
            if not kwargs.get('_moa_prepare_only'):
                response.choices *= 2
            return response
        ask.M.MoAClient.return_value.chat.completions.create.side_effect = duplicate
        with patch.object(calls, 'handle_function_call') as dispatch:
            with self.assertRaisesRegex(m.Block, 'choice'):
                ask.ask('ops', 'check', self.docs)
            dispatch.assert_not_called()

    def test_invalid_record_stops_before_route_or_prepare(self):
        with self.assertRaisesRegex(m.Block, '2000'):
            ask.ask('ops', 'check', {'plan': 'x' * 2001})
        self.route.assert_not_called()
        self.assertEqual(self.actor_steps, 0)

    def test_substituted_advice_stops_before_actor(self):
        self.tamper = 'advice'
        with self.assertRaises(m.Block):
            ask.ask('ops', 'check', self.docs)
        self.assertEqual(self.actor_steps, 0)

    def test_parent_lost_during_startup_cannot_begin_a_trial(self):
        env = {'_MUSE_MOA_TRIAL_PARENT': str(os.getpid()),
               '_MUSE_MOA_TRIAL_DEADLINE': str(ask.time.monotonic() + 30)}
        with patch.dict(os.environ, env), patch.object(ask, 'ask') as run:
            with self.assertRaisesRegex(m.Block, 'trial cancelled'):
                ask._one_shot('ops', dict(task='test', documents=self.docs))
            run.assert_not_called()

    def test_advice_past_the_deadline_cannot_race_a_delayed_timer(self):
        from tools.context import set_interrupt
        # The real watchdog may fire during teardown, even with a synthetic clock.
        self.addCleanup(set_interrupt, False)
        now = 1.

        def late_advice(**kwargs):
            nonlocal now
            self.assertTrue(kwargs.get('_moa_prepare_only'), 'actor started after interruption')
            ready = self.create(**kwargs)
            now = 61.
            return ready

        create = ask.M.MoAClient.return_value.chat.completions.create
        create.side_effect = late_advice
        with patch.object(ask, 'time', NS(monotonic=lambda: now)), \
                patch.dict(os.environ, {'_MUSE_MOA_TRIAL_DEADLINE': '61'}), \
                patch.object(calls, 'handle_function_call') as dispatch:
            with self.assertRaisesRegex(m.Block, 'cancelled'):
                ask._one_shot('ops', dict(task='check', documents=self.docs))
            dispatch.assert_not_called()
        self.assertEqual(self.actor_steps, 0)
        create.assert_called_once()

    def test_stop_at_each_boundary_never_dispatches_or_accepts_a_late_result(self):
        from tools.context import set_interrupt
        expected = ['prepare', 'actor', 'issue', 'read', 'prepare', 'actor']
        create = ask.M.MoAClient.return_value.chat.completions.create

        def observed(label, fn):
            def invoke(*args, **kwargs):
                steps.append('prepare' if kwargs.get('_moa_prepare_only') else label)
                self.assertLessEqual(len(steps), stop, f'{label} started after interruption')
                result = fn(*args, **kwargs)
                if len(steps) == stop:
                    set_interrupt(True)
                return result
            return invoke

        create.side_effect = observed('actor', self.create)
        with patch.object(Documents, 'issue', observed('issue', Documents.issue)), \
                patch.object(calls, 'handle_function_call', observed('read', calls.handle_function_call)):
            for stop in range(len(expected) + 1):
                with self.subTest(stop=stop):
                    self.actor_steps = 0
                    steps = []
                    set_interrupt(stop == 0)
                    try:
                        with self.assertRaisesRegex(m.Block, 'cancelled'):
                            ask.ask('ops', 'check', self.docs)
                        self.assertEqual(steps, expected[:stop])
                    finally:
                        set_interrupt(False)

    def test_substituted_actor_stops_before_request(self):
        self.tamper = 'actor'
        with self.assertRaisesRegex(m.Block, 'actor'):
            ask.ask('ops', 'check', self.docs)
        self.assertEqual(self.actor_steps, 0)

    def test_changed_prepared_receipt_stops_before_second_actor(self):
        self.tamper = 'receipt'
        with self.assertRaises(m.Block):
            ask.ask('ops', 'check', self.docs)
        self.assertEqual(self.actor_steps, 1)

    def test_malformed_proposals_never_dispatch(self):
        with patch.object(calls, 'handle_function_call') as dispatch:
            for raw in ('["path"]', 'null', '{"path":"../plan"}', '{"path":"plan","limit":1}'):
                self.actor_steps = 0
                self.arguments = raw
                with self.subTest(arguments=raw), self.assertRaises(m.Block):
                    ask.ask('ops', 'check', self.docs)
            dispatch.assert_not_called()

    def test_non_list_proposal_never_dispatches(self):
        self.tamper = 'shape'
        with patch.object(calls, 'handle_function_call') as dispatch:
            with self.assertRaises(m.Block):
                ask.ask('ops', 'check', self.docs)
            dispatch.assert_not_called()

    def test_denied_read_stops_without_replay(self):
        with patch.object(calls, 'handle_function_call', return_value='{"error":"denied"}') as dispatch:
            with self.assertRaisesRegex(m.Block, 'read rejected'):
                ask.ask('ops', 'check', self.docs)
            dispatch.assert_called_once()
        self.assertEqual(self.actor_steps, 1)

    def test_exact_multiline_advice_survives_a_read(self):
        advice = 'Read plan.\r\nUse only the receipt.\u2028Do not guess.'
        client = ask.M.MoAClient.return_value.chat.completions
        client._ref_cache_outputs = [('zai:glm-5.3', advice, False)]
        def multiline(**kwargs):
            result = self.create(**kwargs)
            if kwargs.get('_moa_prepare_only'):
                result['guidance'] = result['messages'][-1]['content'] = advice
            else:
                self.assertEqual(kwargs['_moa_prepared_request']['messages'][-1]['content'], advice)
            return result
        client.create.side_effect = multiline
        self.assertEqual(ask.ask('ops', 'check', self.docs)['read'], ['plan'])
        self.assertEqual(self.actor_steps, 2)

    def test_actor_receipt_keeps_utf8_document_text(self):
        text = 'Café: €50 😀 界\nNext | line'
        self.docs['plan'] = text + '\n'
        result = ask.ask('ops', 'check', self.docs)
        self.assertEqual(result['read'], ['plan'])
        final = ask.M.MoAClient.return_value.chat.completions.create.call_args.kwargs
        content = final['_moa_prepared_request']['messages'][-2]['content']
        self.assertEqual(json.loads(content), {'plan': text})
        self.assertIn('Café: €50 😀 界', content)
        self.assertNotIn('\\u', content)

    def test_valid_runner_dispatches_only_the_requested_label(self):
        with patch.object(calls, 'handle_function_call', wraps=calls.handle_function_call) as dispatch:
            result = ask.ask('ops', 'check', self.docs)
            dispatch.assert_called_once()
        self.assertEqual(result['read'], ['plan'])
        self.assertEqual(result['answer'], 'done')
        self.assertEqual(self.actor_steps, 2)


if __name__ == '__main__':
    unittest.main()
