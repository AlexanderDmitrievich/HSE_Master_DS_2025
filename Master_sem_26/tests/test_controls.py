import json
import tempfile
import unittest
from pathlib import Path
from audit_payment_agent.core import (
    FIELDS, generate_payments, read_payments, write_csv, run_checks,
    check_possible_duplicates, check_missing_contracts, check_role_conflicts,
)

CONFIG = {'contract_required_categories': ['IT', 'rent', 'services'], 'require_separate_roles': True}


class ControlTests(unittest.TestCase):
    def test_seed_and_exact_ground_truth(self):
        rows, labels = generate_payments(5000, 42)
        self.assertEqual((rows, labels), generate_payments(5000, 42))
        expected = {(r['payment_id'], tag) for r in labels for tag in r['scenario_type'].split(';') if tag}
        actual = {(r['payment_id'], r['check_id']) for r in run_checks(rows, CONFIG)}
        self.assertEqual(expected, actual)
        self.assertEqual(len(actual), 200)

    def test_duplicate_normalization_and_different_invoice(self):
        rows, _ = generate_payments(20)
        first = dict(rows[10], amount='100.00', invoice_number=' ABC ')
        second = dict(first, payment_id='second', amount='100.0', invoice_number='abc')
        third = dict(first, payment_id='third', invoice_number='different')
        result = check_possible_duplicates([first, second, third])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['related_payment_ids'], ['second'])

    def test_config_exemptions(self):
        rows, _ = generate_payments(20)
        row = dict(rows[10], expense_category='office', contract_id='', initiator_id='E1', approver_id='E1')
        self.assertEqual(check_missing_contracts([row], CONFIG), [])
        self.assertEqual(len(check_role_conflicts([row], CONFIG)), 1)
        self.assertEqual(check_role_conflicts([row], {**CONFIG, 'require_separate_roles': False}), [])

    def test_csv_validation(self):
        rows, _ = generate_payments(20)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.csv'
            write_csv(path, rows, FIELDS)
            self.assertEqual(read_payments(path), rows)
            rows[1]['payment_id'] = rows[0]['payment_id']
            write_csv(path, rows, FIELDS)
            with self.assertRaisesRegex(ValueError, 'повтор payment_id'):
                read_payments(path)
            rows[1]['payment_id'] = 'unique'
            for invalid in ['NaN', '-1', '1.001']:
                rows[1]['amount'] = invalid
                write_csv(path, rows, FIELDS)
                with self.assertRaises(ValueError):
                    read_payments(path)

    def test_small_dataset_rejected(self):
        with self.assertRaises(ValueError):
            generate_payments(19)


if __name__ == '__main__':
    unittest.main()
