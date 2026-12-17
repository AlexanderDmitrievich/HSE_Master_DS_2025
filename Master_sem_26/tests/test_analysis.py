import unittest
from audit_payment_agent.analysis import build_features, score_anomalies, build_sample
from audit_payment_agent.core import generate_payments, run_checks


class AnalysisTests(unittest.TestCase):
    def test_features_fallback(self):
        rows, _ = generate_payments(20)
        rows = [dict(rows[10], payment_id=str(i), supplier_id=f'S{i}', amount=str(v))
                for i, v in enumerate([10, 20, 30])]
        features = build_features(rows)
        self.assertEqual(features[0]['category_median'], 20)
        self.assertEqual(features[0]['supplier_reference_source'], 'category_fallback')
        self.assertEqual(features[0]['category_amount_ratio'], .5)

    def test_scoring_and_extreme_payment(self):
        rows, _ = generate_payments(200)
        rows[-1]['amount'] = '1000000000000.00'
        features = build_features(rows)
        first = score_anomalies(features)
        self.assertEqual(first, score_anomalies(features))
        self.assertGreater(first[-1]['anomaly_percentile'], 95)
        self.assertTrue(all(0 <= row['anomaly_percentile'] <= 100 for row in first))

    def test_sample_priority_exact_size_and_evidence(self):
        rows, _ = generate_payments(200)
        config = {'contract_required_categories': ['IT', 'rent', 'services'], 'require_separate_roles': True}
        findings = run_checks(rows, config)
        scored = score_anomalies(build_features(rows))
        sample = build_sample(rows, findings, scored, 30)
        self.assertEqual(len({r['payment_id'] for r in sample}), 30)
        self.assertEqual([r['control_count'] for r in sample], sorted([r['control_count'] for r in sample], reverse=True))
        self.assertTrue(any(r['selection_basis'] == 'ml' for r in sample))
        self.assertTrue(all(r['selection_reason'] and r['feature_observations'] for r in sample))
        self.assertTrue(all(r['control_evidence'] for r in sample if r['control_count']))
        self.assertEqual(len(build_sample(rows, findings, scored, len(rows))), len(rows))
        for size in [0, -1, 201]:
            with self.assertRaises(ValueError):
                build_sample(rows, findings, scored, size)

    def test_small_and_identical_data(self):
        with self.assertRaises(ValueError):
            score_anomalies([])
        rows, _ = generate_payments(20)
        rows = [dict(rows[10], payment_id=str(i)) for i in range(3)]
        scored = score_anomalies(build_features(rows))
        self.assertEqual([r['anomaly_percentile'] for r in scored], [50, 50, 50])
        self.assertEqual(build_sample(rows, [], scored, 1)[0]['payment_id'], '0')
