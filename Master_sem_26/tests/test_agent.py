import json
from types import SimpleNamespace as NS
import unittest
from audit_payment_agent.agent import run_agent, AgentError
from audit_payment_agent.core import generate_payments

CONFIG = {'contract_required_categories': ['IT'], 'require_separate_roles': True}


def call(name, arguments=None):
    return NS(type='function_call', name=name, arguments=json.dumps(arguments or {}), call_id=name)


def response(output=None, plan=None, status='completed'):
    return NS(output=output or [], output_text=json.dumps(plan), status=status,
              usage=NS(input_tokens=10, output_tokens=5, total_tokens=15))


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.responses = self
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return next(self.replies)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.rows, _ = generate_payments(20)

    def run_with(self, replies, **kwargs):
        return run_agent('Подготовь сводку', self.rows, CONFIG, 20, 42, 'test-model',
                         client=FakeClient(replies), **kwargs)

    def test_tool_loop_grounded_summary_and_usage(self):
        client = FakeClient([response([call('run_analysis')]),
                             response([call('get_payment_evidence', {'payment_id': 'P000001'})]),
                             response(plan={'focus_payment_ids': ['P000001'], 'next_steps': ['compare_invoices']})])
        result = run_agent('Сводка', self.rows, CONFIG, 20, 42, 'test-model', client=client)
        self.assertIn('В выборке: 20', result['summary'])
        self.assertIn('P000001', result['summary'])
        self.assertEqual(result['usage']['total_tokens'], 45)
        self.assertEqual(len(result['log']), 2)
        self.assertFalse(client.requests[0]['store'])
        self.assertEqual(client.requests[0]['tool_choice']['name'], 'run_analysis')
        self.assertNotIn('description', json.dumps(client.requests[-1]['input'], default=lambda obj: obj.__dict__))

    def test_unknown_tool_and_limit(self):
        with self.assertRaises(AgentError):
            self.run_with([response([call('execute_python')])])
        with self.assertRaisesRegex(AgentError, 'лимит'):
            self.run_with([response([call('run_analysis')])], max_calls=0)

    def test_incomplete_and_no_analysis(self):
        with self.assertRaises(AgentError):
            self.run_with([response(status='incomplete')])
        with self.assertRaisesRegex(AgentError, 'не выполнил анализ'):
            self.run_with([response(plan={'focus_payment_ids': [], 'next_steps': []})])

    def test_unsupported_ids(self):
        for pid in ['invented']:
            with self.assertRaises(AgentError):
                self.run_with([response([call('run_analysis')]),
                               response(plan={'focus_payment_ids': [pid], 'next_steps': []})])

    def test_missing_evidence_is_fetched_by_orchestrator(self):
        plan = {'focus_payment_ids': ['P000001', 'P000002'], 'next_steps': []}
        result = self.run_with([response([call('run_analysis')]), response(plan=plan)])
        repairs = [entry for entry in result['log'] if entry.get('initiated_by') == 'orchestrator']
        self.assertEqual([entry['arguments']['payment_id'] for entry in repairs], plan['focus_payment_ids'])
        self.assertTrue(all(entry['output']['control_reasons'] for entry in repairs))
        self.assertIn('P000001', result['summary'])
        with self.assertRaisesRegex(AgentError, 'лимит'):
            self.run_with([response([call('run_analysis')]), response(plan=plan)], max_calls=2)


    def test_local_focus_is_required_and_final_ids_are_constrained(self):
        replies = [response([call('run_analysis')]),
                   response([call('get_sample_candidates', {'focus': 'specific', 'payment_id': 'P000001'})]),
                   response(plan={'focus_payment_ids': ['P000001'], 'next_steps': []})]
        client = FakeClient(replies)
        result = run_agent('Объясни P000001', self.rows, CONFIG, 20, 42, 'test-model',
                           client=client, provider='ollama')
        self.assertEqual(client.requests[1]['tool_choice']['name'], 'get_sample_candidates')
        self.assertEqual(client.requests[2]['tool_choice'], 'none')
        self.assertEqual(client.requests[-1]['text']['format']['schema']['properties']['focus_payment_ids']['items']['enum'], ['P000001'])
        self.assertEqual(result['candidate_focus'], 'specific')
        replies[-1] = response(plan={'focus_payment_ids': ['P000002'], 'next_steps': []})
        with self.assertRaisesRegex(AgentError, 'не соответствуют'):
            run_agent('Объясни P000001', self.rows, CONFIG, 20, 42, 'test-model',
                      client=FakeClient(replies), provider='ollama')

    def test_empty_candidate_result_does_not_substitute_other_payments(self):
        replies = [response([call('run_analysis')]),
                   response([call('get_sample_candidates', {'focus': 'specific', 'payment_id': 'absent'})]),
                   response(plan={'focus_payment_ids': [], 'next_steps': []})]
        result = run_agent('Объясни absent', self.rows, CONFIG, 20, 42, 'test-model',
                           client=FakeClient(replies), provider='ollama')
        self.assertEqual(result['plan']['focus_payment_ids'], [])
        self.assertIn('совпадений в текущей выборке: 0', result['summary'])


    def test_wrong_model_focus_for_explicit_id_is_corrected_and_logged(self):
        client = FakeClient([response([call('run_analysis')]),
                             response([call('get_sample_candidates', {'focus': 'possible_duplicate', 'payment_id': 'P000001'})]),
                             response(plan={'focus_payment_ids': ['P000001'], 'next_steps': []})])
        result = run_agent('Объясни платёж P000001', self.rows, CONFIG, 20, 42, 'test-model',
                           client=client, provider='ollama')
        self.assertEqual(result['candidate_focus'], 'specific')
        self.assertEqual(result['log'][1]['arguments']['focus'], 'possible_duplicate')
        self.assertEqual(result['log'][1]['effective_arguments']['focus'], 'specific')


class ConnectionErrorTests(unittest.TestCase):
    def test_safe_distinct_error_messages(self):
        import httpx
        from openai import AuthenticationError, NotFoundError, RateLimitError, APIConnectionError
        from audit_payment_agent.agent import connection_error_message
        request = httpx.Request('POST', 'https://api.openai.com/v1/responses')
        cases = [(AuthenticationError, 401, None, '401'), (NotFoundError, 404, 'model_not_found', 'модель'),
                 (RateLimitError, 429, 'insufficient_quota', 'баланс')]
        for cls, status, code, expected in cases:
            error = cls('SECRET_MUST_NOT_LEAK', response=httpx.Response(status, request=request),
                        body={'code': code})
            message = connection_error_message(error)
            self.assertIn(expected, message)
            self.assertNotIn('SECRET_MUST_NOT_LEAK', message)
        message = connection_error_message(APIConnectionError(request=request))
        self.assertIn('ключ ещё не проверен', message)
