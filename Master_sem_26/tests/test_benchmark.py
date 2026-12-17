import unittest
from audit_payment_agent.benchmark import generate_holdout, measure_selection, compare_methods, DEFAULT_CONFIG
from audit_payment_agent.core import run_checks
from audit_payment_agent.agent import sample_candidates, explicit_payment_id
from audit_payment_agent.dashboard import analyze


class BenchmarkTests(unittest.TestCase):
    def test_holdout_reproducibility_and_truth(self):
        rows, labels = generate_holdout(300, 101)
        self.assertEqual((rows, labels), generate_holdout(300, 101))
        self.assertNotEqual(rows, generate_holdout(300, 202)[0])
        self.assertEqual(len({r['payment_id'] for r in rows}), 300)
        self.assertEqual(sum(r['expected_flag'] for r in labels), 80)
        self.assertEqual(sum(bool(r['benign_type']) for r in labels), 20)
        expected = {(r['payment_id'], tag) for r in labels for tag in r['scenario_type'].split(';')
                    if tag in {'possible_duplicate', 'missing_contract', 'role_conflict'}}
        actual = {(r['payment_id'], r['check_id']) for r in run_checks(rows, DEFAULT_CONFIG)}
        self.assertEqual(expected, actual)

    def test_metrics_and_sizes(self):
        labels = [{'payment_id': 'a', 'expected_flag': 1, 'scenario_type': 'unusual_high', 'benign_type': ''},
                  {'payment_id': 'b', 'expected_flag': 0, 'scenario_type': '', 'benign_type': 'benign'}]
        scores = measure_selection(['a', 'b'], labels)
        self.assertEqual(scores['precision_at_k'], .5)
        self.assertEqual(scores['recall'], 1)
        self.assertEqual(scores['false_positives'], 1)
        with self.assertRaises(ValueError):
            measure_selection(['a', 'a'], labels)
        rows, labels = generate_holdout(300)
        results = compare_methods(rows, labels, DEFAULT_CONFIG, sizes=[30])
        self.assertEqual({r['method'] for r in results}, {'rules', 'ml', 'hybrid', 'random'})
        self.assertTrue(all(r['selected_count'] == 30 for r in results))

    def test_candidate_tools_and_no_match(self):
        rows, _ = generate_holdout(300)
        data = analyze(rows, DEFAULT_CONFIG, 100)
        candidates = sample_candidates(data, 'possible_duplicate')
        self.assertEqual(candidates['matching_count'], 20)
        self.assertTrue(all('Совпадают поставщик' in row['control_reasons'][0] for row in candidates['payments']))
        largest = sample_candidates(data, 'largest')['payments']
        self.assertEqual(float(largest[0]['amount']), max(float(row['amount']) for row in data['sample']))
        only_rules = {**data, 'sample': [r for r in data['sample'] if r['control_count']]}
        self.assertEqual(sample_candidates(only_rules, 'ml_only')['matching_count'], 0)
        with self.assertRaises(ValueError):
            sample_candidates(data, 'unsupported')


class ExplicitIdTests(unittest.TestCase):
    def test_explicit_single_id_only(self):
        rows = [{'payment_id': 'P000107'}, {'payment_id': 'P000001'}]
        self.assertEqual(explicit_payment_id('Объясни причины отбора платежа P000107. Укажи только его.', rows), 'P000107')
        self.assertIsNone(explicit_payment_id('Покажи дубли', rows))
        self.assertIsNone(explicit_payment_id('Объясни платежи P000107 и P000001', rows))
        self.assertIsNone(explicit_payment_id('Не объясняй платёж P000107', rows))
        self.assertIsNone(explicit_payment_id('Объясни платёж unknown', rows))
