"""Run locally with Hermes Python. --live explicitly opts into two Muse calls."""
import json
import secrets
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normal_test import m

LIVE = __name__ == '__main__' and '--live' in sys.argv
if LIVE:
    sys.argv.remove('--live')


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.client = m.Client()
        self.addCleanup(self.client.close)
        self.options = dict(model=m.MODELS[0], stream=True, stream_options={'include_usage': True})

    def test_invalid_request_still_fails_before_inference(self):
        with self.assertRaisesRegex(m.Block, 'missing transcript'):
            self.client.create(messages=[], **self.options)
        self.assertFalse(self.client.active)

    def test_reject_unapproved_model(self):
        with self.assertRaises(m.Block):
            self.client.create(model='not-allowed', stream=True, messages=[{'role': 'user', 'content': 'test'}])
        self.assertFalse(self.client.active)

    def test_closed_client_rejects_stream(self):
        self.client.close()
        with self.assertRaises(m.Block):
            self.client.create(messages=[{'role': 'user', 'content': 'test'}], **self.options)

    def test_reload_cache_identity(self):
        from agent.auxiliary_client import _client_cache_key
        from pathlib import Path
        import yaml
        version = yaml.safe_load(Path(m.__file__).with_name('plugin.yaml').read_text())['version']
        def key(address):
            return _client_cache_key(m.NAME, async_mode=False, model=m.MODELS[1], base_url=address)
        self.assertNotEqual(key('exec://muse-moa'), key(m.BASE))
        self.assertEqual(m.BASE, f'exec://{m.NAME}/{version}')
        self.assertEqual(self.client.base_url, m.profile.base_url)

    def test_deadline(self):
        import httpx
        self.assertEqual(m.request_seconds(httpx.Timeout(16)), 16)
        self.assertEqual(m.request_seconds(300), 120)
        self.assertEqual(m.request_seconds(None), 100)
        for invalid in (True, 0, -1, float('nan'), float('inf'), 'abc'):
            with self.subTest(invalid=invalid), self.assertRaises(m.Block):
                m.request_seconds(invalid)

    def test_tool_events_still_rejected(self):
        with self.assertRaisesRegex(m.Block, 'unexpected Muse event'):
            m.events([{'kind': 'tool_result'}], m.MODELS[0])

    def live_choice(self, prompt, **kwargs):
        result = self.client.chat.completions.create(
            messages=[{'role': 'user', 'content': prompt}], **self.options, **kwargs)
        self.assertFalse(self.client.active)
        chunks = list(result)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].model, self.options['model'])
        self.assertEqual(chunks[0].object, 'chat.completion.chunk')
        self.assertEqual(len(chunks[0].choices), 1)
        return chunks[0].choices[0]

    @unittest.skipUnless(LIVE, 'requires Muse subscription')
    def test_live_text(self):
        marker = secrets.token_hex(6)
        result = self.live_choice('Return exactly the following token: ' + marker)
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.delta.content, marker)
        self.assertFalse(result.delta.tool_calls)

    @unittest.skipUnless(LIVE, 'requires Muse subscription')
    def test_live_call_without_execution(self):
        marker = secrets.token_hex(6)
        tool = {'type': 'function', 'function': {'name': 'stock_check', 'parameters': {
            'type': 'object', 'properties': {'sku': {'type': 'string'}}, 'required': ['sku']}}}
        result = self.live_choice('Propose a stock check for SKU ' + marker, tools=[tool], tool_choice='required')
        self.assertEqual(result.finish_reason, 'tool_calls')
        self.assertFalse(result.delta.content)
        self.assertEqual(len(result.delta.tool_calls), 1)
        call = result.delta.tool_calls[0]
        self.assertEqual(call.index, 0)
        self.assertRegex(call.id, r'^call_[0-9a-f]{32}$')
        self.assertEqual(call.function.name, 'stock_check')
        self.assertEqual(json.loads(call.function.arguments), {'sku': marker})


if __name__ == '__main__':
    unittest.main()
