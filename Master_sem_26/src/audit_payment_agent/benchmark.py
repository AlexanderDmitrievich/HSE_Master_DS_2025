"""Отдельный синтетический holdout: генератор не использует demo-генератор."""
import argparse
import hashlib
import json
import platform
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from .core import FIELDS, run_checks, write_csv
from .analysis import build_features, score_anomalies, build_sample

DEFAULT_CONFIG = {'contract_required_categories': ['IT', 'rent', 'services'], 'require_separate_roles': True}
SCENARIOS = ['possible_duplicate', 'missing_contract', 'role_conflict', 'unusual_high', 'unusual_low']


def generate_holdout(count=5000, seed=101):
    if count < 300:
        raise ValueError('Для holdout нужно не менее 300 строк')
    rng = random.Random(seed)
    categories = ['IT', 'rent', 'services', 'office']
    base = {'IT': 110000, 'rent': 320000, 'services': 75000, 'office': 18000}
    suppliers = {f'V{i:03}': (categories[i % 4], rng.uniform(.7, 1.8)) for i in range(60)}
    rows = []
    for i in range(count):
        supplier = rng.choice(list(suppliers))
        category, multiplier = suppliers[supplier]
        # Отличается от lognormal demo: смесь gamma и фиксированных периодических оплат.
        factor = rng.gammavariate(8, 1 / 8) if category != 'rent' else rng.choice([.95, 1, 1.05])
        rows.append(dict(zip(FIELDS, [
            f'H-{rng.getrandbits(64):016x}', (date(2026, 4, 1) + timedelta(days=rng.randrange(91))).isoformat(),
            f'{base[category] * multiplier * factor:.2f}', supplier, category,
            rng.choice(['Central', 'East', 'West']), f'BILL-{seed}-{i}', f'AG-{supplier}',
            f'U{rng.randrange(100):03}', f'A{rng.randrange(20):03}', 'Синтетическая оплата'
        ])))
    indices = rng.sample(range(count), 100)
    tags, benign = defaultdict(set), {}
    def mark(index, tag):
        tags[rows[index]['payment_id']].add(tag)
    for a, b in zip(indices[:10], indices[10:20]):
        for field in ['supplier_id', 'invoice_number', 'amount', 'expense_category', 'contract_id']:
            rows[b][field] = rows[a][field]
        mark(a, 'possible_duplicate')
        mark(b, 'possible_duplicate')
    for index in indices[20:35]:
        rows[index]['expense_category'] = 'services'
        rows[index]['contract_id'] = ''
        mark(index, 'missing_contract')
    for index in indices[35:50]:
        rows[index]['initiator_id'] = rows[index]['approver_id']
        mark(index, 'role_conflict')
    for index in indices[50:65]:
        rows[index]['amount'] = f"{float(rows[index]['amount']) * rng.uniform(12, 25):.2f}"
        mark(index, 'unusual_high')
    for index in indices[65:80]:
        rows[index]['amount'] = f"{float(rows[index]['amount']) * rng.uniform(.001, .008):.2f}"
        mark(index, 'unusual_low')
    # Дорогие, но обычные операции; одна категория и регулярный контрагент обеспечивают контекст.
    for index in indices[80:90]:
        rows[index].update(supplier_id='V-ANNUAL', expense_category='IT', contract_id='AG-ANNUAL',
                           amount=f'{rng.uniform(1800000, 2200000):.2f}', description='Плановая годовая лицензия')
        benign[rows[index]['payment_id']] = 'benign_large_annual'
    for index in indices[90:95]:
        rows[index]['amount'] = '50000.00'
        benign[rows[index]['payment_id']] = 'benign_equal_amount_different_invoice'
    for index in indices[95:100]:
        rows[index].update(expense_category='office', contract_id='')
        benign[rows[index]['payment_id']] = 'benign_contract_exemption'
    labels = [{'payment_id': row['payment_id'], 'scenario_type': ';'.join(sorted(tags[row['payment_id']])),
               'expected_flag': int(bool(tags[row['payment_id']])),
               'benign_type': benign.get(row['payment_id'], '')} for row in rows]
    rng.shuffle(rows)
    return rows, labels


def measure_selection(ids, labels):
    if len(set(ids)) != len(ids):
        raise ValueError('Повторы в выборке')
    by_id = {row['payment_id']: row for row in labels}
    if len(by_id) != len(labels) or not set(ids) <= set(by_id):
        raise ValueError('Неоднозначные или отсутствующие метки')
    selected = set(ids)
    targets = {pid for pid, row in by_id.items() if int(row['expected_flag'])}
    tp = len(selected & targets)
    per_scenario = {}
    for scenario in SCENARIOS:
        expected = {pid for pid, row in by_id.items() if scenario in row['scenario_type'].split(';')}
        hits = len(expected & selected)
        per_scenario[scenario] = {'selected': hits, 'total': len(expected), 'recall': hits / len(expected) if expected else None}
    return {'selected_count': len(ids), 'true_positives': tp, 'false_positives': len(ids) - tp,
            'precision_at_k': tp / len(ids) if ids else None,
            'recall': tp / len(targets) if targets else None,
            'scenario_coverage': sum(item['selected'] > 0 for item in per_scenario.values()),
            'per_scenario': per_scenario,
            'benign_selected': dict(Counter(by_id[pid]['benign_type'] for pid in ids if by_id[pid].get('benign_type')))}


def compare_methods(rows, labels, config, sizes=(30, 100), model_seed=42):
    if {r['payment_id'] for r in rows} != {r['payment_id'] for r in labels}:
        raise ValueError('Набор меток должен точно совпадать с набором платежей')
    start = perf_counter()
    findings = run_checks(rows, config)
    rules_seconds = perf_counter() - start
    start = perf_counter()
    scored = score_anomalies(build_features(rows), model_seed)
    ml_seconds = perf_counter() - start
    counts = defaultdict(set)
    for item in findings:
        counts[item['payment_id']].add(item['check_id'])
    rules = sorted(rows, key=lambda row: (-len(counts[row['payment_id']]), row['payment_id']))
    ml = sorted(scored, key=lambda row: (-row['anomaly_score'], row['payment_id']))
    random_ids = sorted(row['payment_id'] for row in rows)
    random.Random(model_seed).shuffle(random_ids)
    results = []
    for size in sizes:
        if not 1 <= size <= len(rows):
            raise ValueError('Недопустимый размер выборки')
        strategies = {
            'rules': [r['payment_id'] for r in rules[:size]],
            'ml': [r['payment_id'] for r in ml[:size]],
            'hybrid': [r['payment_id'] for r in build_sample(rows, findings, scored, size)],
            'random': random_ids[:size],
        }
        for method, ids in strategies.items():
            results.append({'method': method, 'k': size, **measure_selection(ids, labels),
                            'selection_ids': ids, 'rules_seconds': rules_seconds, 'ml_seconds': ml_seconds})
    return results


def main():
    parser = argparse.ArgumentParser(description='Независимый синтетический эксперимент')
    parser.add_argument('--count', type=int, default=5000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[101, 202, 303])
    parser.add_argument('--sizes', type=int, nargs='+', default=[30, 100])
    parser.add_argument('--output-dir', type=Path, default=Path('reports/benchmark'))
    parser.add_argument('--data-dir', type=Path, default=Path('data/holdout'))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds должны быть уникальны')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results, hashes = [], {}
    for seed in args.seeds:
        rows, labels = generate_holdout(args.count, seed)
        payment_path = args.data_dir / f'payments_{seed}.csv'
        write_csv(payment_path, rows, FIELDS)
        write_csv(args.data_dir / f'labels_{seed}.csv', labels,
                  ['payment_id', 'scenario_type', 'expected_flag', 'benign_type'])
        hashes[str(seed)] = hashlib.sha256(payment_path.read_bytes()).hexdigest()
        for item in compare_methods(rows, labels, DEFAULT_CONFIG, args.sizes):
            all_results.append({'dataset_seed': seed, **item})
    import sklearn
    manifest = {'generator': 'holdout_v1_gamma_mixture', 'count': args.count, 'seeds': args.seeds,
                'sizes': args.sizes, 'model_seed': 42, 'n_estimators': 200, 'config': DEFAULT_CONFIG,
                'python': platform.python_version(), 'sklearn': sklearn.__version__, 'sha256': hashes,
                'evaluation': 'retrospective_transductive_no_parameter_tuning',
                'rules_tie_break': 'payment_id ASC; fill to K with unflagged IDs when necessary'}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (args.output_dir / 'metrics.json').write_text(json.dumps(all_results, indent=2), encoding='utf-8')
    flat = [{key: value for key, value in item.items() if not isinstance(value, (dict, list))} for item in all_results]
    write_csv(args.output_dir / 'metrics.csv', flat, list(flat[0]))
    aggregate = []
    for size in args.sizes:
        for method in ['rules', 'ml', 'hybrid', 'random']:
            items = [row for row in all_results if row['k'] == size and row['method'] == method]
            aggregate.append({'k': size, 'method': method,
                              'mean_precision': sum(row['precision_at_k'] for row in items) / len(items),
                              'mean_recall': sum(row['recall'] for row in items) / len(items),
                              'min_coverage': min(row['scenario_coverage'] for row in items),
                              'max_coverage': max(row['scenario_coverage'] for row in items)})
    (args.output_dir / 'aggregate.json').write_text(json.dumps(aggregate, indent=2), encoding='utf-8')
    lines = ['# Сравнение на независимых синтетических данных', '',
             'Параметры модели зафиксированы до эксперимента. Это отдельный генератор, не реальные банковские данные.',
             'Isolation Forest обучается без меток на каждой оцениваемой выгрузке; это ретроспективный поиск, не тест прогноза по истории.',
             'Метки необычных сумм обозначают искусственные целевые сценарии, а не доказанные нарушения.', '',
             '| Seed | K | Метод | Precision@K | Recall | Покрыто типов из 5 | Обычных в выборке |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for item in all_results:
        lines.append(f"| {item['dataset_seed']} | {item['k']} | {item['method']} | {item['precision_at_k']:.3f} | {item['recall']:.3f} | {item['scenario_coverage']} | {item['false_positives']} |")
    lines += ['', '## Как читать результаты', '',
              'Rules: число разных контролей, затем ID. Если контролей недостаточно, оставшиеся места до K заполняются по ID; это явно заданный baseline.',
              'Hybrid: правила имеют абсолютный приоритет, ML сортирует внутри группы. При K ниже числа контролей ML-only случаи не попадут в выборку.',
              'ML: только оценка необычности; random: воспроизводимая случайная выборка. Все методы получают одинаковое K.',
              'В каждом наборе 80 целевых платежей: 20 участников дублей и по 15 случаев остальных четырёх типов; 20 сложных нормальных случаев.',
              'В metrics.json приведены recall каждого сценария, выбранные ID и попадания сложных нормальных случаев. '
              'False positives — обычные операции по учебным меткам, а не установленная оценка ошибок в реальном банке.',
              'Между seeds показана устойчивость к трём реализациям одного генератора; независимость от всех модельных предположений не утверждается.',
              'Правила ожидаемо узнают формализованные нарушения. Преимущество гибрида заранее не гарантируется. '
              'Для практического внедрения необходима отдельная разметка аудиторами и проверка на реальных данных.']
    (args.output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Эксперимент завершён: {args.output_dir / "report.md"}')


if __name__ == '__main__':
    main()
