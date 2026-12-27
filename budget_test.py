"""Byte-exact tests of the serialized interface and visible context bound."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normal_test import m
from protocol_test import TOOL, decision


class Budget(unittest.TestCase):
    def setUp(self):
        self.client = m.Client()
        self.addCleanup(self.client.close)

    def render(self, messages, **options):
        with patch.object(self.client, 'infer', return_value=decision('final', 'ok')) as call:
            self.client.create(model=m.MODELS[0], messages=messages, **options)
            return call.call_args.args[1]

    def test_catalog_and_existing_receipts_survive_pressure(self):
        tools = [dict(type='function', function=dict(TOOL['function'], name=f'lookup_{i}',
                                                    description=f'call {i} ' + 'description ' * 140))
                 for i in range(40)]
        messages = [dict(role='system', content='Use only approved records.'),
                    dict(role='developer', content='Never execute. Propose only.'),
                    dict(role='user', content='first question and data ' + 'A' * 50000),
                    dict(role='assistant', content='', tool_calls=[dict(id='receipt_1', type='function',
                         function=dict(name='prior', arguments='{}'))]),
                    dict(role='tool', tool_call_id='receipt_1', content='result:' + 'ß' * 22000),
                    dict(role='assistant', content='noted'), dict(role='user', content='second request'),
                    dict(role='user', content='advisory note: prefer the current record')]
        rendered = self.render(messages, tools=tools)
        payload = json.loads(rendered.split('\n', 1)[1])
        self.assertEqual(payload['messages'], messages)
        self.assertEqual(set(payload['functions']), {t['function']['name'] for t in tools})
        for tool in tools:
            f = tool['function']
            self.assertEqual(payload['functions'][f['name']],
                             [f['description'], f['parameters']['properties'], ['key']])
        self.assertLess(len(rendered.encode()), 262144)

    def test_exact_prompt_limit_includes_json_escapes_and_utf8(self):
        def messages(pad):
            return [dict(role='user', content='x\n😀\\"' + 'z' * pad)]
        base = self.render(messages(0), tools=[TOOL])
        pad = 262144 - len(base.encode())
        self.assertEqual(len(self.render(messages(pad), tools=[TOOL]).encode()), 262144)
        with patch.object(self.client, 'infer', side_effect=AssertionError('over budget')):
            with self.assertRaisesRegex(m.Block, r'input too large.*262145.*262144.*(shorten|reduce)'):
                self.client.create(model=m.MODELS[0], messages=messages(pad + 1), tools=[TOOL])

    def test_context_metadata_is_conservative(self):
        for model in m.MODELS:
            self.assertEqual(m.profile.get_model_context_length(model), 65536)
        self.assertIsNone(m.profile.get_model_context_length('other-provider'))

    def test_nonstandard_schema_never_loses_constraints(self):
        schema = {'type': 'object', 'properties': {'x': {'type': 'integer'}},
                  'minProperties': 1, 'additionalProperties': False}
        tool = dict(type='function', function={'name': 'exact', 'parameters': schema})
        payload = json.loads(self.render([dict(role='user', content='go')], tools=[tool]).split('\n', 1)[1])
        self.assertEqual(payload['functions']['exact']['parameters'], schema)

    def test_only_forced_tool_is_exposed(self):
        choice = dict(type='function', function={'name': 'lookup'})
        tools = [TOOL, dict(type='function', function=dict(name='omitted', description='private def'))]
        with patch.object(self.client, 'infer', return_value=decision('lookup', '{"key":"x"}')) as call:
            self.client.create(model=m.MODELS[1], messages=[dict(role='user', content='go')],
                               tools=tools, tool_choice=choice)
            self.assertNotIn('private def', call.call_args.args[1])
            self.assertEqual(call.call_args.args[2], ['lookup'])


if __name__ == '__main__':
    unittest.main()
