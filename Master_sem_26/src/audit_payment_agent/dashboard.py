"""Обработка загруженного CSV и подготовка выгрузок без файлов на диске."""
import csv
import io
import json
import zipfile
from collections import Counter
from .core import read_payment_stream, run_checks
from .analysis import build_features, score_anomalies, build_sample, FEATURE_NAMES


def parse_upload(content):
    return read_payment_stream(io.StringIO(content.decode('utf-8-sig'), newline=''))


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)
    return stream.getvalue().encode('utf-8-sig')


def analyze(payments, config, sample_size, seed=42):
    if len(payments) < 2 or not 1 <= sample_size <= len(payments):
        raise ValueError('Нужно не менее двух платежей; размер выборки — от 1 до числа операций')
    findings = run_checks(payments, config)
    scored = score_anomalies(build_features(payments), seed)
    sample = build_sample(payments, findings, scored, sample_size)
    import sklearn
    metadata = {'payments': len(payments), 'sample_size': len(sample), 'seed': seed,
                'model': 'IsolationForest', 'sklearn_version': sklearn.__version__,
                'n_estimators': 200, 'features': FEATURE_NAMES, 'max_samples': 'auto',
                'contamination': 'auto', 'min_supplier_history': 5, 'config': config,
                'selection_policy': 'control_count DESC, anomaly_score DESC, payment_id ASC',
                'findings_by_check': dict(Counter(item['check_id'] for item in findings))}
    files = {'sample.csv': csv_bytes(sample), 'features.csv': csv_bytes(scored)}
    for name, value in [('sample.json', sample), ('findings.json', findings), ('metadata.json', metadata)]:
        files[name] = json.dumps(value, ensure_ascii=False, indent=2).encode('utf-8')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return {'sample': sample, 'findings': findings, 'metadata': metadata,
            'files': files, 'archive': buffer.getvalue()}
