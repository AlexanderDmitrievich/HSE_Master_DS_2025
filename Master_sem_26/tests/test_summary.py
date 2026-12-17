import unittest
from audit_payment_agent.agent import compact_summary, recommendation_details, render_summary


def row(pid, amount, checks, percentile=50):
    return {'payment_id': pid, 'amount': amount, 'control_count': len(set(checks)),
            'control_evidence': [{'check_id': check} for check in checks],
            'control_reasons': ['Основание'], 'anomaly_percentile': percentile}


def result(rows):
    return {'sample': rows, 'metadata': {'payments': 100}}


class SummaryTests(unittest.TestCase):
    def test_overlap_and_duplicate_findings_count_unique_payments(self):
        data = result([row('a', '10.10', ['missing_contract', 'missing_contract', 'role_conflict']),
                       row('b', '20.20', ['missing_contract'])])
        self.assertEqual(compact_summary(data)['sample_checks']['missing_contract'], 2)
        details, excluded = recommendation_details(data, ['compare_invoices', 'review_anomalies'])
        self.assertEqual(excluded, ['compare_invoices', 'review_anomalies'])
        self.assertEqual({d['step'] for d in details}, {'request_contracts', 'review_approvals'})
        self.assertEqual(next(d for d in details if d['step'] == 'request_contracts')['amount_rub'], '30.30')
        text = render_summary(data, {'focus_payment_ids': [], 'next_steps': ['compare_invoices']})
        self.assertNotIn('Сопоставить счета', text)
        self.assertIn('Не заполнен номер договора: 2; сумма: 30.30 RUB', text)
        self.assertIn('не складываются', text)

    def test_anomaly_threshold_and_no_findings(self):
        data = result([row('a', '1.00', [], 98.99)])
        self.assertEqual(recommendation_details(data, ['review_anomalies']), ([], ['review_anomalies']))
        data['sample'][0]['anomaly_percentile'] = 99
        details, excluded = recommendation_details(data, [])
        self.assertEqual(details[0]['step'], 'review_anomalies')
        self.assertEqual(details[0]['payment_ids'], ['a'])
        self.assertEqual(excluded, [])

    def test_duplicates_count_payments_not_groups(self):
        data = result([row('a', '100', ['possible_duplicate']), row('b', '100', ['possible_duplicate'])])
        details, _ = recommendation_details(data, ['compare_invoices', 'compare_invoices'])
        self.assertEqual(len(details), 1)
        self.assertEqual(details[0]['payment_count'], 2)
