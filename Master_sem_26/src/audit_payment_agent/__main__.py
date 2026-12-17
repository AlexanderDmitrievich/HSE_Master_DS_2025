"""Командная строка: generate / check / analyze."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .core import FIELDS, generate_payments, read_payments, run_checks, write_csv


def main():
    parser = argparse.ArgumentParser(description='Учебный анализ платежей поставщикам')
    commands = parser.add_subparsers(dest='command', required=True)
    generate = commands.add_parser('generate', help='Создать синтетические данные')
    generate.add_argument('--count', type=int, default=5000)
    generate.add_argument('--seed', type=int, default=42)
    generate.add_argument('--output-dir', type=Path, default=Path('data'))
    check = commands.add_parser('check', help='Выполнить три контроля')
    check.add_argument('--input', type=Path, default=Path('data/demo_payments.csv'))
    check.add_argument('--config', type=Path, default=Path('config.json'))
    check.add_argument('--output-dir', type=Path, default=Path('reports'))
    analyze = commands.add_parser('analyze', help='ML-анализ и целевая выборка')
    analyze.add_argument('--input', type=Path, default=Path('data/demo_payments.csv'))
    analyze.add_argument('--config', type=Path, default=Path('config.json'))
    analyze.add_argument('--output-dir', type=Path, default=Path('reports/analysis'))
    analyze.add_argument('--sample-size', type=int, default=30)
    analyze.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == 'generate':
            rows, labels = generate_payments(args.count, args.seed)
            write_csv(args.output_dir / 'demo_payments.csv', rows, FIELDS)
            write_csv(args.output_dir / 'demo_labels.csv', labels, ['payment_id', 'scenario_type', 'expected_flag'])
            print(f'Создано платежей: {len(rows)}. Каталог: {args.output_dir}')
        else:
            config = json.loads(args.config.read_text(encoding='utf-8'))
            if (not isinstance(config.get('contract_required_categories'), list)
                    or not all(isinstance(item, str) for item in config['contract_required_categories'])
                    or not isinstance(config.get('require_separate_roles'), bool)):
                raise ValueError('Неверные типы параметров конфигурации')
            rows = read_payments(args.input)
            findings = run_checks(rows, config)
            if args.command == 'analyze':
                from .analysis import build_features, score_anomalies, build_sample, FEATURE_NAMES
                if not 1 <= args.sample_size <= len(rows) or len(rows) < 2:
                    raise ValueError('Нужно не менее двух платежей и размер выборки от 1 до числа платежей')
                scored = score_anomalies(build_features(rows), args.seed)
                sample = build_sample(rows, findings, scored, args.sample_size)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                write_csv(args.output_dir / 'features.csv', scored, list(scored[0]))
                (args.output_dir / 'sample.json').write_text(
                    json.dumps(sample, ensure_ascii=False, indent=2), encoding='utf-8')
                export = [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                           for key, value in item.items()} for item in sample]
                write_csv(args.output_dir / 'sample.csv', export, list(export[0]))
                import sklearn
                metadata = {'sample_size': len(sample), 'seed': args.seed,
                            'model': 'IsolationForest', 'sklearn_version': sklearn.__version__,
                            'n_estimators': 200, 'max_samples': 'auto', 'contamination': 'auto',
                            'features': FEATURE_NAMES, 'min_supplier_history': 5,
                            'config': config, 'input': str(args.input),
                            'selection_policy': 'control_count DESC, anomaly_score DESC, payment_id ASC',
                            'sample_basis_counts': dict(Counter(item['selection_basis'] for item in sample))}
                (args.output_dir / 'analysis_metadata.json').write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / 'findings.json').write_text(
                json.dumps(findings, ensure_ascii=False, indent=2), encoding='utf-8')
            flat = [{**item, 'evidence': json.dumps(item['evidence'], ensure_ascii=False),
                     'related_payment_ids': ';'.join(item['related_payment_ids'])} for item in findings]
            write_csv(args.output_dir / 'findings.csv', flat,
                      ['payment_id', 'check_id', 'reason', 'evidence', 'related_payment_ids'])
            summary = {'payments': len(rows), 'flagged_payments': len({f['payment_id'] for f in findings}),
                       'findings_by_check': dict(Counter(f['check_id'] for f in findings))}
            (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, ImportError) as error:
        parser.exit(2, f'Ошибка: {error}\n')


if __name__ == '__main__':
    main()
