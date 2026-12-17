import unittest
from audit_payment_agent.evaluate_agent import assess


class AgentEvaluationTests(unittest.TestCase):
    def response(self, ids):
        rows = [dict(payment_id='duplicate', amount='10', control_count=1,
                     control_evidence=[{'check_id': 'possible_duplicate'}]),
                dict(payment_id='large', amount='100', control_count=1,
                     control_evidence=[{'check_id': 'role_conflict'}])]
        return {'result': {'sample': rows, 'metadata': {'payments': 5000}},
                'plan': {'focus_payment_ids': ids}, 'summary': 'фильтры из свободного запроса не применяются'}

    def test_wrong_focus_fails_and_empty_ml_is_valid(self):
        self.assertTrue(assess('duplicates', 'possible_duplicate', self.response(['duplicate']))['passed'])
        self.assertFalse(assess('duplicates', 'possible_duplicate', self.response(['large']))['passed'])
        self.assertTrue(assess('largest', 'largest', self.response(['large']))['passed'])
        self.assertFalse(assess('largest', 'largest', self.response(['duplicate']))['passed'])
        self.assertTrue(assess('ml_only', 'ml_only', self.response([]))['passed'])
        self.assertFalse(assess('ml_only', 'ml_only', self.response(['large']))['passed'])
        self.assertTrue(assess('specific', 'large', self.response(['large']))['passed'])
        self.assertTrue(assess('unsupported', 'unsupported', self.response([]))['passed'])
