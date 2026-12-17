"""Запуск: python -m streamlit run app.py"""
import os
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
import streamlit as st
from audit_payment_agent.core import FIELDS, generate_payments
from audit_payment_agent.dashboard import analyze, csv_bytes, parse_upload

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Аудит платежей', page_icon='🔎', layout='wide')
st.title('Отбор платежей для аудиторской проверки')
st.caption('Контрольные проверки и поиск необычных операций • Учебный прототип')
st.write('Загрузите платежи, задайте размер выборки и изучите основания отбора.')

source = st.radio('Источник данных', ['Демонстрационные данные', 'Загрузить CSV'], horizontal=True)
try:
    if source == 'Загрузить CSV':
        upload = st.file_uploader('Платежи в CSV (UTF-8, разделитель — запятая)', type=['csv'])
        with st.expander('Формат файла'):
            st.write('Одна валюта — RUB. Даты YYYY-MM-DD, суммы с десятичной точкой. Обязательные колонки:')
            st.code(','.join(FIELDS))
        if upload is None:
            st.session_state.pop('result', None)
            st.info('Выберите CSV или переключитесь на демонстрационные данные.')
            st.stop()
        content = upload.getvalue()
        payments = parse_upload(content)
        fingerprint = hashlib.sha256(content).hexdigest()
    else:
        payments, _ = generate_payments(5000, 42)
        fingerprint = 'demo-5000-42'
        st.download_button('Скачать демонстрационные платежи', csv_bytes(payments),
                           'demo_payments.csv', 'text/csv')
    if len(payments) < 2:
        raise ValueError('Для ML-анализа нужно не менее двух платежей.')
except (ValueError, UnicodeError, OSError) as error:
    st.session_state.pop('result', None)
    st.error(f'Не удалось прочитать данные: {error}')
    st.stop()

st.success(f'Данные готовы: {len(payments):,} платежей. '
           f"Период: {min(row['payment_date'] for row in payments)} — {max(row['payment_date'] for row in payments)}")
with st.expander('Предпросмотр исходных данных'):
    st.dataframe(payments[:100], hide_index=True)

config = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
with st.expander('Условия контроля'):
    st.write('Обязательные категории договора: ' + ', '.join(config['contract_required_categories']))
    st.write('Разделение ролей: ' + ('обязательно' if config['require_separate_roles'] else 'не проверяется'))
    st.caption('Учебные условия задаются в config.json.')

size = st.number_input('Размер выборки', min_value=1, max_value=len(payments),
                       value=min(30, len(payments)), step=1, key=f'size-{fingerprint}')
seed = st.number_input('Seed для воспроизводимости', min_value=0, max_value=4294967295, value=42, step=1)
signature = (fingerprint, int(size), int(seed), json.dumps(config, sort_keys=True))
if st.session_state.get('result_signature') != signature:
    st.session_state.pop('result', None)
    st.session_state.pop('agent_response', None)
    st.session_state.pop('agent_error', None)

if st.button('Запустить анализ', type='primary'):
    st.session_state.pop('agent_response', None)
    st.session_state.pop('agent_error', None)
    st.session_state.pop('result', None)
    try:
        with st.spinner('Выполняем проверки, обучаем модель и формируем выборку…'):
            result = analyze(payments, config, int(size), int(seed))
        st.session_state.result = result
        st.session_state.result_signature = signature
    except (ValueError, ImportError) as error:
        st.error(f'Не удалось выполнить анализ: {error}')

st.subheader('Запрос ИИ-агенту')
st.caption('Агент анализирует весь файл с размером выборки выше. Фильтры и изменение условий через запрос пока не поддерживаются.')
provider_label = st.radio('Провайдер модели', ['OpenAI API', 'Ollama локально'], horizontal=True)
provider = 'ollama' if provider_label == 'Ollama локально' else 'openai'
if provider == 'ollama':
    api_key = None
    model = st.selectbox('Локальная модель', ['qwen3:4b', 'qwen3:1.7b'])
    st.caption('Без API-ключа и оплаты запросов. Требуется запущенный Ollama с загруженной моделью. Данные отправляются только на 127.0.0.1:11434.')
else:
    api_key = os.getenv('OPENAI_API_KEY') or st.text_input('API-ключ OpenAI', type='password', key='api_key', help='Хранится только в памяти текущей сессии. Не попадает в отчёты и журнал.')
    model = st.text_input('Модель OpenAI', value=os.getenv('OPENAI_MODEL', 'gpt-6.3-astra'))
request = st.text_area('Запрос аудитора', value='Проанализируй платежи и подготовь краткую сводку по выборке. Выдели операции для первоочередной проверки.', max_chars=4000)
st.caption(('При запуске агента запрос, сводные показатели и реквизиты выбранных операций '
           '(ID, суммы и причины) передаются в OpenAI API. Свободные назначения платежей не передаются.') if provider == 'openai' else 'Анализ и работа модели выполняются локально.')
if provider == 'openai' and not api_key:
    st.info('Введите API-ключ в скрытое поле выше или задайте OPENAI_API_KEY перед запуском. Обычный анализ доступен без ключа.')
if st.button('Выполнить запрос агента', disabled=not bool((provider == 'ollama' or api_key) and model.strip())):
    from audit_payment_agent.agent import run_agent, AgentError
    st.session_state.pop('agent_response', None)
    st.session_state.pop('agent_error', None)
    st.session_state.pop('result', None)
    try:
        with st.spinner('Агент вызывает инструменты и готовит сводку…'):
            response = run_agent(request, payments, config, int(size), int(seed), model.strip(), api_key=api_key, provider=provider, deadline_seconds=600 if provider == 'ollama' else 180)
        st.session_state.agent_response = response
        st.session_state.result = response['result']
        st.session_state.result_signature = signature
    except AgentError as error:
        st.session_state.agent_error = {'message': str(error), 'log': error.log, 'usage': error.usage}
    except (ValueError, ImportError) as error:
        st.error(str(error))
if 'agent_error' in st.session_state:
    st.error(st.session_state.agent_error['message'])
    with st.expander('Диагностика агента'):
        st.json(st.session_state.agent_error)
if 'agent_response' in st.session_state:
    response = st.session_state.agent_response
    st.subheader('Сводка агента')
    st.caption('Модель: ' + response['model'])
    st.text('Запрос: ' + response['request'])
    st.text(response['summary'])
    st.caption('Модель выбирает акценты и следующие шаги; числа и основания в сводке подставляются из результатов Python.')
    with st.expander('Журнал инструментов и расход токенов'):
        st.json({'model': response['model'], 'calls': response['log'], 'usage': response['usage'], 'excluded_next_steps': response.get('excluded_next_steps', [])})
    st.download_button('Скачать сводку агента', response['summary'], 'agent_summary.txt', 'text/plain')
    st.download_button('Скачать журнал агента', json.dumps({key: value for key, value in response.items() if key != 'result'}, ensure_ascii=False, indent=2),
                       'agent_log.json', 'application/json')

if 'result' not in st.session_state:
    st.info('Нажмите «Запустить анализ», чтобы сформировать выборку для текущих настроек.')
    st.stop()

result = st.session_state.result
sample = result['sample']
left, middle, right = st.columns(3)
left.metric('Платежей в выборке', len(sample))
middle.metric('С контролями', sum(row['control_count'] > 0 for row in sample))
right.metric('Только по ML', sum(row['control_count'] == 0 for row in sample))
from audit_payment_agent.agent import sample_breakdown
st.subheader('Состав выборки по типам контролей')
st.dataframe([{'Тип контроля': item['label'], 'Платежей': item['payment_count'],
               'Сумма, RUB': item['amount_rub']} for item in sample_breakdown(result)], hide_index=True)
st.caption('Внутри типа считаются уникальные платежи. Один платёж может входить в несколько типов; суммы и количества между типами не складываются.')
st.subheader('Выборка')
st.caption('Сначала — число сработавших контролей, затем — оценка необычности ML. '
           'Процентиль ML не является вероятностью нарушения.')
table = [{'Место': row['sample_rank'], 'Платёж': row['payment_id'], 'Дата': row['payment_date'],
          'Поставщик': row['supplier_id'], 'Сумма, RUB': float(row['amount']),
          'Контролей': row['control_count'], 'Процентиль ML': round(row['anomaly_percentile'], 2),
          'Основание': '; '.join(row['control_reasons']) or 'Необычность по ML'} for row in sample]
st.dataframe(table, hide_index=True, width='stretch')

st.subheader('Причины отбора платежа')
selected_id = st.selectbox('Выберите платёж', [row['payment_id'] for row in sample])
row = next(item for item in sample if item['payment_id'] == selected_id)
st.write(row['selection_reason'])
st.write(row['feature_observations'])
st.caption('Соотношения с медианами — контекст операции, а не причинное объяснение решения модели.')
if row['control_evidence']:
    for evidence in row['control_evidence']:
        st.write(evidence['reason'])
        st.json(evidence['evidence'])
else:
    st.write('Контрольные проверки не сработали.')
if row['related_payment_ids']:
    st.write('Связанные платежи (могут находиться вне выборки):')
    st.dataframe([item for item in payments if item['payment_id'] in row['related_payment_ids']], hide_index=True)
with st.expander('Исходные реквизиты выбранного платежа'):
    st.json({key: row[key] for key in FIELDS})

st.subheader('Скачать результаты')
a, b, c = st.columns(3)
a.download_button('Выборка CSV', result['files']['sample.csv'], 'sample.csv', 'text/csv')
b.download_button('Выборка JSON', result['files']['sample.json'], 'sample.json', 'application/json')
c.download_button('Все результаты ZIP', result['archive'], 'audit_results.zip', 'application/zip')
st.caption('ZIP содержит выборку, признаки и оценки всех операций, срабатывания контролей и параметры анализа. '
           'Обычный анализ выполняется локально. При запуске ИИ-агента выбранные показатели передаются модели через API.')
