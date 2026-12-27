"""Negative tests for diagnostics: never incur a model call."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from normal_test import m
from protocol_test import TOOL
from tools.registry import registry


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
        for extra in ('model-providers/muse-moa/old.py', 'muse-moa-guard/nested/extra.yaml',
                      'muse-moa-guard/old.py', 'muse-moa/plugin.yaml'):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                plugins = home / 'plugins'
                shutil.copytree(ROOT / 'muse_moa', plugins / 'model-providers/muse-moa')
                shutil.copytree(ROOT / 'muse_moa_guard', plugins / 'muse-moa-guard')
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
    unittest.main()
