"""Contract and validation tests. No credentials, network, or inference."""
from copy import deepcopy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normal_test import m


SCHEMA = {'type': 'object', 'properties': {'key': {'type': 'string'}}, 'required': ['key']}
TOOL = dict(type='function', function=dict(name='lookup', description='Look up a code.',
                                           parameters=SCHEMA))
MESSAGES = [dict(role='user', content='Read the supplied record.')]
BASE = dict(model=m.MODELS[0], messages=MESSAGES)


def decision(kind, answer):
    return json.dumps(dict(kind=kind, answer=answer))


class Protocol(unittest.TestCase):
    def setUp(self):
        self.client = m.Client()
        self.addCleanup(self.client.close)

    def test_reject_nonfinite_and_malformed_unicode(self):
        for text in ('1e500', '-1e500', 'NaN', 'Infinity', '-Infinity', r'"\udc00"',
                     r'{"\ud800":1}', r'{"val":"\ud800"}', '{"a":1,"a":2}', b'\xff'):
            with self.subTest(text=text), self.assertRaises(m.Block):
                m.loads(text)
        self.assertEqual(m.loads(r'"\ud83d\ude0a"'), '😊')
        self.assertEqual(m.loads('1e2'), 100)
        with self.assertRaises(m.Block):
            m.encode(float('nan'))

    def test_bad_shapes_are_terminal_before_inference(self):
        cases = [dict(n=True), dict(n=1.0), dict(tools=[None]), dict(tools=[{'type': 'function'}]),
                 dict(tools=[dict(type='function', function={'name': [], 'parameters': SCHEMA})]),
                 dict(tool_choice={'type': 'function', 'function': None}),
                 dict(response_format=[]), dict(response_format={'type': 'json_schema'}),
                 dict(response_format={'type': 'json_schema', 'json_schema': {'schema': {'type': 'bad'}}}),
                 dict(messages=[dict(role='user', content=[None])]),
                 dict(messages=[dict(role='user', content='\ud800')]),
                 dict(messages=MESSAGES + [dict(role='assistant', tool_calls=[None], content='')]),
                 dict(messages=MESSAGES + [dict(role='assistant', tool_calls={}, content='')]),
                 dict(messages=MESSAGES + [dict(role='tool', tool_call_id={}, content='')])]
        with patch.object(self.client, 'infer', side_effect=AssertionError('must not run')):
            for index, kw in enumerate(cases):
                with self.subTest(index=index), self.assertRaises(m.Block):
                    self.client.create(**{**BASE, **kw})

    def test_schema_choice_preserves_strict_valid_branches(self):
        for combine in ('oneOf', 'anyOf', 'allOf'):
            schema = {'type': 'object', combine: [SCHEMA, {'properties': {'code': {'type': 'integer'}},
                                                          'required': ['code']}]}
            opts = [dict(type='function', function=dict(name='lookup', parameters=schema))]
            untouched = deepcopy(opts)
            menu = m.catalog(opts, 'auto')
            self.assertEqual(untouched, opts)
            args = {'key': 'x', 'code': 1} if combine == 'allOf' else {'key': 'x'}
            self.assertTrue(m.Validator(schema).is_valid(args))
            self.assertEqual(m.decode(decision('lookup', m.encode(args)), menu)[1], args)
            with self.assertRaises(m.Block):
                m.decode(decision('lookup', m.encode(dict(args, stray='no'))), menu)
            with self.assertRaises(m.Block):
                m.decode(decision('lookup', '{}'), menu)

    def test_fixed_objects_allow_exact_matches_only(self):
        fast, slow = {'mode': 'fast'}, {'mode': 'slow'}
        for options in (dict(const=fast), dict(enum=[fast, slow])):
            with self.subTest(options=options):
                schema = dict(type='object', **options)
                tool = dict(type='function', function=dict(name='lookup', parameters=schema))
                menu = m.catalog([tool], 'required')
                self.assertEqual(m.decode(decision('lookup', m.encode(fast)), menu), ('lookup', fast))
                for wrong in (dict(mode='other'), dict(fast, extra=True), {}):
                    with self.assertRaises(m.Block):
                        m.decode(decision('lookup', m.encode(wrong)), menu)
        # An explicit contradictory schema must not be loosened.
        schema = dict(type='object', const=fast, additionalProperties=False)
        menu = m.catalog([dict(type='function', function=dict(name='lookup', parameters=schema))], None)
        with self.assertRaises(m.Block):
            m.decode(decision('lookup', m.encode(fast)), menu)

    def test_composed_fixed_objects_do_not_open_other_branches(self):
        automatic = {'mode': 'auto'}
        manual = {'mode': 'manual', 'level': 1}
        options = {'properties': {'mode': {'const': 'manual'}, 'level': {'type': 'integer'}},
                   'required': ['mode', 'level']}
        for fixed in ({'const': automatic}, {'enum': [automatic, {'mode': 'quiet'}]}):
            for keyword in ('oneOf', 'anyOf'):
                for branch in (fixed, {'allOf': [fixed]}):
                    schema = {'type': 'object', keyword: [branch, options]}
                    menu = m.catalog([dict(type='function', function=dict(name='lookup', parameters=schema))], None)
                    for args in (automatic, manual):
                        self.assertEqual(m.decode(decision('lookup', m.encode(args)), menu)[1], args)
                    for args in (dict(manual, other=1), dict(automatic, level=2), {}, {'mode': 'wrong'}):
                        with self.assertRaises(m.Block):
                            m.decode(decision('lookup', m.encode(args)), menu)

    def test_explicit_schema_closure_stays_authoritative(self):
        fixed = {'const': {'mode': 'auto'}}
        for clause in ('additionalProperties', 'unevaluatedProperties'):
            schema = {'type': 'object', 'allOf': [{**fixed, clause: False}]}
            menu = m.catalog([dict(type='function', function=dict(name='lookup', parameters=schema))], None)
            with self.assertRaises(m.Block):
                m.decode(decision('lookup', m.encode(fixed['const'])), menu)

    def test_event_order_integrity_and_framing(self):
        cfg = dict(kind='run_model_configured', command_id='test', provider_id='meta', model_id=m.MODELS[0])
        end = dict(kind='run_terminal', command_id='test', terminal='completed', text=decision('final', 'ok'))
        self.assertEqual(m.events([cfg, end], m.MODELS[0]), end['text'])
        for rows in ([end, cfg], [cfg, cfg, end], [cfg, dict(kind=[]), end], [cfg, end, end],
                     [cfg, dict(end, command_id='no')], [cfg, dict(kind='tool_result'), end],
                     [dict(cfg, provider_id='other'), end], [cfg, dict(end, text=None)],
                     [dict(cfg, command_id=True), dict(end, command_id=True)]):
            with self.subTest(rows=rows), self.assertRaises(m.Block):
                m.events(rows, m.MODELS[0])
        for line in (b'{}', b'[]', b'null', b'{"payload":42}', b'bad line'):
            with self.subTest(line=line), patch.object(m, 'invoke', return_value=line), self.assertRaises(m.Block):
                self.client.create(**BASE, stream=True)

    def test_wire_requires_matching_usage_record(self):
        rows = [dict(kind='run_model_configured', model_id=m.MODELS[0], provider_id='meta',
                     command_id='test'), dict(kind='run_terminal', command_id='test', terminal='completed',
                                              text=decision('final', 'ok'))]
        raw = '\n'.join(m.encode(dict(payload=row, payload_type=tag)) for row, tag in zip(
            rows, ('run.model.configured', 'run.terminal.completed')))
        with patch.object(m, 'invoke', return_value=raw.encode()), self.assertRaises(m.Block):
            self.client.create(**BASE)

    def test_no_mixed_commands_or_unexpected_envelopes(self):
        cfg = dict(kind='run_model_configured', command_id='test', provider_id='meta', model_id=m.MODELS[0])
        end = dict(kind='run_terminal', command_id='test', terminal='completed', text=decision('final', 'ok'))
        with self.assertRaises(m.Block):
            m.events([cfg, dict(kind='run_output_delta', command_id='other'), end], m.MODELS[0])
        with self.assertRaises(m.Block):
            m.events([cfg, end, dict(kind='run_output_delta', command_id='test')], m.MODELS[0])
        raw = '\n'.join(m.encode(dict(payload=row, payload_type='tool.result')) for row in [cfg, end])
        with patch.object(m, 'invoke', return_value=raw.encode()), self.assertRaises(m.Block):
            self.client.create(**BASE)

    def test_usage_route_drift_and_repeated_calls_are_terminal(self):
        cfg = dict(kind='run_model_configured', command_id='test', provider_id='meta', model_id=m.MODELS[0])
        end = dict(kind='run_terminal', command_id='test', terminal='completed', text=decision('final', 'ok'))
        usage = dict(kind='run_usage', command_id='test', calls=1, completed_calls=1, failed_calls=0,
                     cancelled_calls=0, models=[dict(model=m.MODELS[0], calls=1)])
        self.assertEqual(m.events([cfg, usage, end], m.MODELS[0]), end['text'])
        for incorrect in (dict(usage, calls=2), dict(usage, failed_calls=1),
                          dict(usage, models=[dict(model='wrong', calls=1)]), dict(usage, calls=True)):
            with self.subTest(usage=incorrect), self.assertRaises(m.Block):
                m.events([cfg, incorrect, end], m.MODELS[0])

    def test_strict_choice_applies_before_and_after_decision(self):
        for choice in ('required', dict(type='function', function={'name': 'lookup'})):
            with patch.object(m, 'invoke', return_value=b'') as transport, self.assertRaises(m.Block):
                self.client.create(**BASE, tools=[TOOL], tool_choice=choice)
            schema = json.loads(transport.call_args.args[-1])
            self.assertEqual(schema['properties']['kind']['enum'], ['lookup'])
            with patch.object(self.client, 'infer', return_value=decision('final', 'no')), self.assertRaises(m.Block):
                self.client.create(**BASE, tools=[TOOL], tool_choice=choice)
        with patch.object(self.client, 'infer', return_value=decision('lookup', '{"key":"a"}')):
            with self.assertRaises(m.Block):
                self.client.create(**BASE, tools=[TOOL], tool_choice='none')

    def test_invalid_decision_cannot_emit_any_chunk(self):
        for raw in ('bad', decision('lookup', '{"key":1}'), decision('lookup', '{"key":"x","key":"y"}'),
                    decision('other', '{}'), decision('final', '   '), decision('final', 'x' * 64001)):
            with patch.object(self.client, 'infer', return_value=raw), self.assertRaises(m.Block):
                self.client.create(**BASE, tools=[TOOL], stream=True)

    def test_nullable_count_means_one_completion(self):
        with patch.object(self.client, 'infer', return_value=decision('final', 'ok')):
            self.assertEqual(self.client.create(**BASE, n=None).choices[0].message.content, 'ok')

    def test_nullable_stream_means_nonstream(self):
        with patch.object(self.client, 'infer', return_value=decision('final', 'ok')) as infer:
            reply = self.client.create(**BASE, stream=None)
            self.assertEqual(reply.choices[0].message.content, 'ok')
            for flag in (1, 0, 'false', [], {}):
                with self.subTest(flag=flag), self.assertRaises(m.Block):
                    self.client.create(**BASE, stream=flag)
            self.assertEqual(infer.call_count, 1)

    def test_schema_snapshot_does_not_follow_changes_during_inference(self):
        tool = deepcopy(TOOL)
        def changed(*args):
            tool['function']['parameters']['properties']['key']['type'] = 'integer'
            return decision('lookup', '{"key":42}')
        with patch.object(self.client, 'infer', side_effect=changed), self.assertRaises(m.Block):
            self.client.create(**BASE, tools=[tool])
        response = dict(type='json_schema', json_schema={'schema': deepcopy(SCHEMA)})
        def changed_response(*args):
            response['json_schema']['schema']['properties']['key']['type'] = 'integer'
            return decision('final', '{"key":42}')
        with patch.object(self.client, 'infer', side_effect=changed_response), self.assertRaises(m.Block):
            self.client.create(**BASE, response_format=response)

    def test_provider_request_must_be_real_json(self):
        schema = {'type': 'object', 'properties': {33: {'type': 'number'}}}
        with patch.object(self.client, 'infer', side_effect=AssertionError('must not run')):
            with self.assertRaises(m.Block):
                self.client.create(**BASE, tools=[dict(type='function', function=dict(name='bad', parameters=schema))])
            with self.assertRaises(m.Block):
                self.client.create(model=m.MODELS[0], messages=[dict(role='user', content='\ud800')])
        with self.assertRaises(m.Block):
            m.decode('\ud800', {})

    def test_response_schema_keys_rejected_before_json_coercion(self):
        schema = {'type': 'object', 'properties': {33: {'type': 'string'}}}
        fmt = dict(type='json_schema', json_schema=dict(schema=schema))
        with patch.object(self.client, 'infer', side_effect=AssertionError('must not run')):
            with self.assertRaises(m.Block):
                self.client.create(**BASE, response_format=fmt)

    def test_open_unevaluated_policy_cannot_be_silently_rewritten(self):
        for policy in (True, {'type': 'integer'}):
            schema = dict(SCHEMA, unevaluatedProperties=policy)
            with self.subTest(policy=policy), self.assertRaises(m.Block):
                m.catalog([dict(type='function', function=dict(name='x', parameters=schema))], None)
        schema = dict(SCHEMA, unevaluatedProperties=False)
        self.assertIn('x', m.catalog([dict(type='function', function=dict(name='x', parameters=schema))], None))

    def test_nonfinite_structured_answer_rejected(self):
        with patch.object(self.client, 'infer', return_value=decision('final', '{"n":1e500}')):
            with self.assertRaises(m.Block):
                self.client.create(**BASE, response_format={'type': 'json_object'})


if __name__ == '__main__':
    unittest.main()
