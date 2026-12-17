import io
import json
from pathlib import Path
import unittest
import zipfile
from streamlit.testing.v1 import AppTest
from audit_payment_agent.core import generate_payments
from audit_payment_agent.dashboard import parse_upload, csv_bytes, analyze


class DashboardTests(unittest.TestCase):
    def test_upload_and_archive(self):
        rows, _ = generate_payments(20)
        self.assertEqual(parse_upload(csv_bytes(rows)), rows)
        config = {'contract_required_categories': ['IT'], 'require_separate_roles': True}
        result = analyze(rows, config, 7)
        with zipfile.ZipFile(io.BytesIO(result['archive'])) as archive:
            self.assertEqual(len(json.loads(archive.read('sample.json'))), 7)
            self.assertIn('features.csv', archive.namelist())
        for content in [b'bad,header\n1,2', b'\xff']:
            with self.assertRaises((ValueError, UnicodeError)):
                parse_upload(content)
        malformed = csv_bytes(rows).decode('utf-8-sig') + 'extra,values\n'
        with self.assertRaises(ValueError):
            parse_upload(malformed.encode())

    def test_app_workflow_and_stale_results(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=120).run()
        self.assertFalse(app.exception)
        app.number_input[0].set_value(7).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['result']['sample']), 7)
        app.selectbox[0].select(app.selectbox[0].options[-1]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('download_button')), 4)
        app.number_input[0].set_value(8).run()
        self.assertNotIn('result', app.session_state)
        app.radio[0].set_value('Загрузить CSV').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('file_uploader')), 1)

    def test_agent_interface_with_mock_api(self):
        from unittest.mock import patch
        from test_agent import FakeClient, response, call
        from audit_payment_agent.agent import run_agent
        def fake_run(*args, **kwargs):
            client = FakeClient([response([call('run_analysis')]),
                                 response(plan={'focus_payment_ids': [], 'next_steps': []})])
            return run_agent(*args, client=client, **kwargs)
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-only', 'OPENAI_MODEL': 'test-model'}), \
             patch('audit_payment_agent.agent.run_agent', side_effect=fake_run):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=120).run()
            app.number_input[0].set_value(7).run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertIn('В выборке: 7', app.session_state['agent_response']['summary'])
            self.assertEqual(len(app.get('download_button')), 6)
            app.number_input[0].set_value(8).run()
            self.assertNotIn('agent_response', app.session_state)


if __name__ == '__main__':
    unittest.main()
