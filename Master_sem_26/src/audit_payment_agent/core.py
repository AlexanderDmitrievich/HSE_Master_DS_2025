"""Генерация данных и детерминированные контрольные проверки."""
import csv
import random
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

FIELDS = ['payment_id', 'payment_date', 'amount', 'supplier_id', 'expense_category',
          'department', 'invoice_number', 'contract_id', 'initiator_id', 'approver_id', 'description']


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_payments(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return read_payment_stream(stream)


def read_payment_stream(stream):
    """Общий валидатор для файлов CLI и загруженного в интерфейс текста."""
    reader = csv.DictReader(stream)
    missing = set(FIELDS) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f'Отсутствуют колонки: {sorted(missing)}')
    rows = []
    for number, row in enumerate(reader, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'Строка {number}: число значений не совпадает с заголовком')
        rows.append({key: value.strip() for key, value in row.items()})
    seen = set()
    for number, row in enumerate(rows, 2):
        for field in FIELDS:
            if field not in {'contract_id', 'description'} and not row[field]:
                raise ValueError(f'Строка {number}: пустое поле {field}')
        if row['payment_id'] in seen:
            raise ValueError(f'Строка {number}: повтор payment_id')
        seen.add(row['payment_id'])
        try:
            date.fromisoformat(row['payment_date'])
            amount = Decimal(row['amount'])
            if not amount.is_finite() or amount <= 0 or amount != amount.quantize(Decimal('.01')):
                raise ValueError('сумма должна быть положительной, до двух знаков после точки')
        except (ValueError, InvalidOperation) as error:
            raise ValueError(f'Строка {number}: неверная дата или сумма: {error}') from error
    return rows


def generate_payments(count=5000, seed=42):
    """count — итоговое число строк. Метки формируются отдельно от данных."""
    if count < 20:
        raise ValueError('Нужно не менее 20 платежей')
    rng = random.Random(seed)
    categories = {'IT': 150000, 'rent': 250000, 'office': 15000, 'services': 60000}
    suppliers = {f'S{i:03}': (rng.choice(list(categories)), rng.uniform(.5, 2)) for i in range(1, 81)}
    supplier_ids = list(suppliers)
    weights = [rng.uniform(.1, 3) for _ in supplier_ids]
    rows = []
    for i in range(count):
        supplier = rng.choices(supplier_ids, weights=weights, k=1)[0]
        category, scale = suppliers[supplier]
        amount = rng.lognormvariate(0, .45) * categories[category] * scale
        rows.append(dict(zip(FIELDS, [
            f'P{i + 1:06}', (date(2026, 1, 1) + timedelta(days=rng.randrange(90))).isoformat(),
            f'{amount:.2f}', supplier, category, rng.choice(['HQ', 'North', 'South']),
            f'INV-{i + 1:06}', f'C-{supplier}', f'E{rng.randrange(1, 51):03}',
            f'E{rng.randrange(51, 61):03}', f'Оплата расходов категории {category}'
        ])))
    # Непересекающиеся блоки сценариев; дубликат маркируется с обеих сторон.
    block = max(1, count // 100)
    tags = defaultdict(set)
    for i in range(block):
        source, target = rows[i], rows[block + i]
        for field in ['supplier_id', 'invoice_number', 'amount', 'expense_category', 'contract_id']:
            target[field] = source[field]
        for row in (source, target):
            tags[row['payment_id']].add('possible_duplicate')
    for row in rows[2 * block:3 * block]:
        row['expense_category'] = 'IT'
        row['contract_id'] = ''
        tags[row['payment_id']].add('missing_contract')
    for row in rows[3 * block:4 * block]:
        row['initiator_id'] = row['approver_id']
        tags[row['payment_id']].add('role_conflict')
    # Нормальные сложные примеры: одинаковые суммы по разным счетам.
    for row in rows[4 * block:5 * block]:
        row['amount'] = '100000.00'
    labels = [{'payment_id': row['payment_id'], 'scenario_type': ';'.join(sorted(tags[row['payment_id']])),
               'expected_flag': int(bool(tags[row['payment_id']]))} for row in rows]
    return rows, labels


def check_possible_duplicates(payments):
    groups = defaultdict(list)
    for row in payments:
        # Регистр и пробелы по краям номера счёта несущественны.
        key = (row['supplier_id'], row['invoice_number'].strip().casefold(), Decimal(row['amount']))
        groups[key].append(row)
    findings = []
    for group in groups.values():
        if len(group) > 1:
            for row in group:
                findings.append(finding(row, 'possible_duplicate',
                    'Совпадают поставщик, номер счёта и сумма',
                    {key: row[key] for key in ['supplier_id', 'invoice_number', 'amount']},
                    [other['payment_id'] for other in group if other['payment_id'] != row['payment_id']]))
    return findings


def finding(row, check_id, reason, evidence, related=None):
    return {'payment_id': row['payment_id'], 'check_id': check_id, 'reason': reason,
            'evidence': evidence, 'related_payment_ids': related or []}


def check_missing_contracts(payments, config):
    required = set(config['contract_required_categories'])
    return [finding(row, 'missing_contract', 'Не заполнен номер договора в обязательной категории',
                    {'expense_category': row['expense_category'], 'contract_id': row['contract_id']})
            for row in payments if row['expense_category'] in required and not row['contract_id'].strip()]


def check_role_conflicts(payments, config):
    if not config['require_separate_roles']:
        return []
    return [finding(row, 'role_conflict', 'Инициатор и согласующий совпадают',
                    {'initiator_id': row['initiator_id'], 'approver_id': row['approver_id']})
            for row in payments if row['initiator_id'] == row['approver_id']]


def run_checks(payments, config):
    return (check_possible_duplicates(payments) + check_missing_contracts(payments, config)
            + check_role_conflicts(payments, config))
