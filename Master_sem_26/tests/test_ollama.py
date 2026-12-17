import io
import json
import unittest
from unittest.mock import patch, MagicMock
from audit_payment_agent.agent import run_agent
from audit_payment_agent.core import generate_payments
from audit_payment_agent.ollama_client import OllamaClient


class OllamaTests(unittest.TestCase):
    def test_local_agent_loop(self):
        plans = [
            {'action': 'run_analysis', 'payment_id': '', 'focus_payment_ids': [], 'next_steps': []},
            {'action': 'get_sample_candidates', 'focus': 'specific', 'payment_id': 'P000001', 'focus_payment_ids': [], 'next_steps': []},
            {'action': 'final', 'payment_id': '', 'focus_payment_ids': ['P000001'], 'next_steps': ['compare_invoices']},
        ]
        streams = [io.BytesIO(json.dumps({'done': True, 'done_reason': 'stop',
                    'message': {'content': json.dumps(plan)}, 'prompt_eval_count': 10, 'eval_count': 5}).encode()) for plan in plans]
        opener = MagicMock()
        opener.open.side_effect = streams
        rows, _ = generate_payments(20)
        with patch('audit_payment_agent.ollama_client.build_opener', return_value=opener):
            result = run_agent('Подготовь сводку', rows, {'contract_required_categories': ['IT'],
                               'require_separate_roles': True}, 20, 42, 'qwen3:4b', provider='ollama')
        self.assertIn('P000001', result['summary'])
        self.assertEqual(result['provider'], 'ollama')
        self.assertEqual(result['usage']['total_tokens'], 45)
        for args in opener.open.call_args_list:
            request = args.args[0]
            self.assertEqual(request.full_url, 'http://127.0.0.1:11434/api/chat')
            self.assertIsNone(request.get_header('Authorization'))
        first = json.loads(opener.open.call_args_list[0].args[0].data)
        self.assertEqual(first['format']['properties']['action']['enum'], ['run_analysis'])

    def test_only_local_models(self):
        with self.assertRaises(ValueError):
            OllamaClient().create(model='cloud-model')
