"""Признаки, оценка необычности и объяснимая целевая выборка."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import log, log1p, isfinite
from statistics import median

FEATURE_NAMES = ['log_amount', 'log_category_ratio', 'log_supplier_ratio', 'log_supplier_count']


def build_features(payments, min_supplier_history=5):
    categories, suppliers = defaultdict(list), defaultdict(list)
    for row in payments:
        amount = float(row['amount'])
        if not isfinite(amount) or amount <= 0:
            raise ValueError('Для ML сумма должна быть конечной и положительной')
        categories[row['expense_category']].append(amount)
        suppliers[row['supplier_id']].append(amount)
    category_medians = {key: median(values) for key, values in categories.items()}
    supplier_medians = {key: median(values) for key, values in suppliers.items()}
    result = []
    for row in payments:
        amount = float(row['amount'])
        category_median = category_medians[row['expense_category']]
        count = len(suppliers[row['supplier_id']])
        fallback = count < min_supplier_history
        supplier_median = category_median if fallback else supplier_medians[row['supplier_id']]
        result.append({
            'payment_id': row['payment_id'], 'log_amount': log1p(amount),
            'log_category_ratio': log(amount / category_median),
            'log_supplier_ratio': log(amount / supplier_median),
            'log_supplier_count': log1p(count), 'category_median': category_median,
            'supplier_reference_median': supplier_median, 'supplier_history_count': count,
            'supplier_reference_source': 'category_fallback' if fallback else 'supplier',
            'category_amount_ratio': amount / category_median,
            'supplier_amount_ratio': amount / supplier_median,
        })
    return result


def score_anomalies(features, seed=42):
    if len(features) < 2:
        raise ValueError('Для анализа нужно не менее двух платежей')
    from sklearn.ensemble import IsolationForest
    matrix = [[row[name] for name in FEATURE_NAMES] for row in features]
    model = IsolationForest(n_estimators=200, max_samples='auto', contamination='auto',
                            random_state=seed, n_jobs=1)
    model.fit(matrix)
    # score_samples: меньшие значения означают большую необычность.
    scores = [-float(value) for value in model.score_samples(matrix)]
    ordered = sorted(scores)
    # Средний ранг для связок; одинаковые оценки дают одинаковый процентиль.
    return [{**row, 'anomaly_score': score,
             'anomaly_percentile': 100 * ((bisect_left(ordered, score) + bisect_right(ordered, score) - 1) / 2) / (len(scores) - 1)}
            for row, score in zip(features, scores)]


def build_sample(payments, findings, scored, sample_size):
    """Точное K уникальных платежей; связанные оплаты не расходуют места автоматически."""
    if not 1 <= sample_size <= len(payments):
        raise ValueError(f'Размер выборки должен быть от 1 до {len(payments)}')
    evidence = defaultdict(list)
    for item in findings:
        evidence[item['payment_id']].append(item)
    scores = {row['payment_id']: row for row in scored}
    if set(scores) != {row['payment_id'] for row in payments}:
        raise ValueError('Оценки ML должны покрывать все платежи')
    ordered = sorted(payments, key=lambda row: (
        -len({f['check_id'] for f in evidence[row['payment_id']]}),
        -scores[row['payment_id']]['anomaly_score'], row['payment_id']))
    selected = []
    for rank, row in enumerate(ordered[:sample_size], 1):
        items = evidence[row['payment_id']]
        score = scores[row['payment_id']]
        count = len({item['check_id'] for item in items})
        reason = (f'Приоритет по {count} контролям; внутри этой группы — по оценке ML.' if count else
                  'Дополнение выборки по убыванию оценки необычности ML; контроли не сработали.')
        observations = (f"Сумма / медиана категории: {score['category_amount_ratio']:.2f}; "
                        f"сумма / опорная медиана поставщика: {score['supplier_amount_ratio']:.2f}; "
                        f"платежей поставщику: {score['supplier_history_count']}. "
                        f"Источник опорной медианы: {score['supplier_reference_source']}.")
        selected.append({**row, 'sample_rank': rank, 'control_count': count,
                         'selection_basis': 'controls_and_ml' if count else 'ml',
                         'selection_reason': reason, 'control_reasons': [item['reason'] for item in items],
                         'control_evidence': items,
                         'related_payment_ids': sorted({pid for item in items for pid in item['related_payment_ids']}),
                         'anomaly_score': score['anomaly_score'],
                         'anomaly_percentile': score['anomaly_percentile'],
                         'feature_observations': observations})
    return selected
