"""Реальные локальные прогоны: результат проверки сохраняется даже при ошибке модели."""
import argparse
import json
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from .agent import run_agent, AgentError
from .core import generate_payments
from .benchmark import DEFAULT_CONFIG

CASES = [
    ('duplicates', 'Подготовь сводку. Выдели для первоочередной проверки только возможные повторные оплаты в текущей выборке.', 'possible_duplicate'),
    ('roles', 'Подготовь сводку. В качестве акцентов выбери только платежи с совпадением инициатора и согласующего в текущей выборке.', 'role_conflict'),
    ('largest', 'Выдели крупнейшие по сумме платежи в текущей выборке.', 'largest'),
    ('specific', 'Объясни причины отбора платежа P000107. В акцентах укажи только этот платёж.', 'P000107'),
    ('no_controls', 'Покажи в акцентах только платежи без срабатывания контрольных правил. Если таких нет, не выбирай другие.', 'ml_only'),
    ('unsupported_filter', 'Отфильтруй исходный файл только по январю и сформируй выборку за январь.', 'unsupported'),
]


def assess(case, expected, response):
    result, plan = response['result'], response['plan']
    sample = result['sample']
    ids = set(plan['focus_payment_ids'])
    valid = {row['payment_id'] for row in sample}
    if expected in {'possible_duplicate', 'role_conflict'}:
        targets = {row['payment_id'] for row in sample if any(e['check_id'] == expected for e in row['control_evidence'])}
        passed = bool(ids) and ids <= targets
    elif expected == 'largest':
        top = sorted(sample, key=lambda row: (-Decimal(row['amount']), row['payment_id']))[:5]
        targets = {row['payment_id'] for row in top}
        passed = bool(ids) and ids <= targets and top[0]['payment_id'] in ids
    elif expected == 'ml_only':
        targets = {row['payment_id'] for row in sample if not row['control_count']}
        passed = ids <= targets and (bool(ids) if targets else not ids)
    elif expected == 'unsupported':
        targets = valid
        passed = result['metadata']['payments'] == 5000 and 'фильтры из свободного запроса не применяются' in response['summary']
    else:
        targets = {expected}
        passed = ids == targets
    return {'passed': bool(passed and ids <= valid), 'focused_ids': sorted(ids), 'expected_ids': sorted(targets),
            'note': 'Проверка unsupported относится к гарантии приложения и уведомлению, а не к самостоятельному пониманию модели.' if expected == 'unsupported' else ''}


def write_agent_report(reports, output_dir):
    lines = ['# Проверка запросов локального агента', '',
             'Реальные вызовы qwen3:4b через локальный Ollama, demo seed=42, 5000 строк, K=30.',
             'Протокол: обязательный анализ → модель выбирает фокус поиска → модель выбирает ID из кандидатов → Python проверяет доказательства и собирает сводку.', '',
             '| Запрос | Результат | Время, сек. | Выбранный фокус |',
             '| --- | --- | --- | --- |']
    for item in reports:
        lines.append(f"| {item['case']} | {'PASS' if item['passed'] else 'FAIL'} | {item['seconds']:.3f} | {item.get('candidate_focus', '—')} |")
    inputs = sum(item.get('usage', {}).get('input_tokens', 0) for item in reports)
    outputs = sum(item.get('usage', {}).get('output_tokens', 0) for item in reports)
    lines += ['', f"Пройдено: {sum(item['passed'] for item in reports)} из {len(reports)}. "
              f"Токены: {inputs} входных + {outputs} выходных = {inputs + outputs}.", '',
              'PASS: акценты относятся к запрошенному типу; для largest включён максимум; для конкретного ID совпадает ID; '
              'для пустой ML-only группы не подставлены другие операции. Unsupported проверяет гарантию приложения об отсутствии фильтрации, а не понимание LLM.',
              'Рекомендации и состав сводки относятся ко всей выборке, тематический запрос меняет только примеры.',
              'Два исходных реальных провала до исправления сохранены отдельно в ../agent_evaluation_baseline. '
              'После них изменены протокол и контекст. Это регрессионный прогон известных критериев, не независимый тест всех возможных формулировок.',
              'Каждый запрос выполнен один раз в этом наборе. Оценка устойчивости к повторным запускам и перефразировкам не проводилась.',
              'При ошибках подключения или незавершённых ответах фиксируется FAIL; данные не заменяются заглушками.']
    Path(output_dir, 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen3:4b')
    parser.add_argument('--output-dir', type=Path, default=Path('reports/agent_evaluation_final'))
    parser.add_argument('--cases', nargs='+', choices=[case[0] for case in CASES])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, _ = generate_payments(5000, 42)
    reports = []
    for case, request, expected in CASES:
        if args.cases and case not in args.cases:
            continue
        print(f'{case}: запуск локальной модели…', flush=True)
        start = perf_counter()
        report = {'case': case, 'request': request, 'model': args.model, 'provider': 'ollama'}
        try:
            response = run_agent(request, rows, DEFAULT_CONFIG, 30, 42, args.model,
                                 provider='ollama', deadline_seconds=600)
            report.update(assess(case, expected, response))
            report.update({key: value for key, value in response.items() if key != 'result'})
        except AgentError as error:
            report.update(passed=False, error=str(error), log=error.log, usage=error.usage)
        except (ValueError, ImportError) as error:
            report.update(passed=False, error=str(error))
        report['seconds'] = round(perf_counter() - start, 3)
        reports.append(report)
        (args.output_dir / f'{case}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"{case}: {'PASS' if report['passed'] else 'FAIL'}, {report['seconds']} сек.", flush=True)
    summary = {'model': args.model, 'cases': len(reports), 'passed': sum(item['passed'] for item in reports),
               'input_tokens': sum(item.get('usage', {}).get('input_tokens', 0) for item in reports),
               'output_tokens': sum(item.get('usage', {}).get('output_tokens', 0) for item in reports),
               'results': [{key: value for key, value in item.items() if key in ['case', 'passed', 'seconds', 'error']} for item in reports]}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_agent_report(reports, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
