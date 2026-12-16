# Классификация образцов WDBC

Вариант В. Студент на семинаре по MLOps передаёт 30 числовых признаков образца и получает класс `benign` или `malignant`. Проект предназначен для демонстрации жизненного цикла ML на открытом наборе данных. Клиническое применение находится вне рамок проекта.

`load_breast_cancer()` загружает 569 размеченных строк из scikit-learn без сетевого запроса. Базовая модель — `StandardScaler` и `LogisticRegression`. Кандидат — `GradientBoostingClassifier`. Airflow вызывает те же четыре функции, что и CLI. После проверки качества MLflow регистрирует модель, а FastAPI читает опубликованный выпуск из локального каталога.

## Запуск

Нужны Python 3.12.7 и обычный CPU. Для первой установки нужен доступ к источнику Python-пакетов, для контейнера — Docker. Выполняйте команды из корня репозитория.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python pipeline.py --offline --gate-only
python pipeline.py --offline --shifted --gate-only  # ожидается код 1
python pipeline.py
mlflow ui --backend-store-uri "sqlite:///$PWD/state/breast_cancer/mlflow.db"
```

Команда без `--offline` пишет два запуска и регистрирует кандидата в MLflow. UI доступен на локальном порту 5000. Отчёты и модели сохраняются в `state/breast_cancer/evaluations` и `state/breast_cancer/releases`.

## Проверочная выборка

В `eval.jsonl` 18 размеченных строк WDBC (7 malignant и 11 benign) и 2 невалидных запроса. Поле `row` ссылается на строку исходного набора, полный вход попадает в отчёт оценки. Строки отобраны стратифицированно с seed 42 и исключены из обучения. Метка `boundary` означает, что средний радиус в диапазоне 13,5–16,5. Это учебная категория, в которой есть оба класса.

Верный прогноз совпадает с меткой, невалидный запрос должен отклоняться. Порог выпуска — accuracy не ниже 0,90 на валидных строках (минимум 17 из 18) и успешное отклонение обоих невалидных запросов. Маленькая выборка подходит для демонстрации gate, но для выводов о качестве на новых данных нужна более крупная независимая выборка. Флаг `--shifted` имитирует нарушение порядка признаков при оценке.

## Airflow

Установите Airflow 2.10.5 с официальными ограничениями для Python 3.12, затем установите зависимости проекта, сохраняя закреплённую версию Airflow.

```bash
python -m pip install "apache-airflow==2.10.5" --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt
python -m pip install "apache-airflow==2.10.5" -r requirements.txt
python -m pip check
export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow db migrate
airflow dags test breast_cancer_release 2026-01-01
airflow dags test breast_cancer_release 2026-01-02 --conf '{"shifted": true}'  # validate должен завершиться ошибкой
airflow dags test breast_cancer_release 2026-01-03
```

Проверьте в выводе порядок `prepare → evaluate → validate → publish`. После второго запуска значение `state/breast_cancer/active` должно совпасть с первым. После третьего оно должно измениться, а первый выпуск должен остаться на диске.

## API и Docker

После выпуска выполните в одном терминале `python -m uvicorn app:app --port 8000`. В другом подготовьте пример запроса и проверьте ответы.

```bash
request="$(python -c 'import json; from sklearn.datasets import load_breast_cancer; print(json.dumps({"features": load_breast_cancer().data[180].tolist()}))')"
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d "$request"
```

`features` — ровно 30 конечных чисел в порядке `load_breast_cancer().feature_names`. Ответ содержит `label`, `version`, `request_id` и `processing_ms`. Невалидный запрос получает 422. Настройки `PROJECT_STATE`, `RELEASE_DIR` и `MLFLOW_TRACKING_URI` перечислены в `.env.example`.

Остановите локальный Uvicorn перед проверкой контейнера на том же порту. Повторите три запроса выше после старта контейнера.

```bash
docker build -t wdbc-mlops:1 .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/state/breast_cancer:/state:ro" wdbc-mlops:1
```

GitHub Actions запускает тесты и gate при push и pull request. Если сервис не стартует, сначала проверьте наличие файла `active` и каталога выпуска. Если gate блокирует выпуск, проверьте порядок признаков и матрицу ошибок в отчёте. Если Airflow не видит DAG, проверьте `AIRFLOW__CORE__DAGS_FOLDER` и вывод `airflow dags list-import-errors`.

## Мониторинг и откат

Сервис пишет в stdout ID запроса и выпуска, статус, время и прогноз. Входные признаки в логах отсутствуют. Отслеживаем p95 времени ответа, доли 422 и 5xx и accuracy по тем же 18 контрольным строкам после каждого выпуска. Пример порогов для учебного стенда — p95 выше 100 мс, 5xx выше 1% за 100 запросов или accuracy ниже 0,90. При росте 422 сначала сверяем схему с клиентом. В проекте контрольные метки известны заранее. Для новых учебных строк метки добавляет проверяющий по ID примера вне логов сервиса.

Для отката запустите сервис через `RELEASE_DIR="$PWD/state/breast_cancer/releases/<предыдущий-ID>" python -m uvicorn app:app --port 8000`. Повторите smoke-test и убедитесь, что `/version` возвращает предыдущий ID. При развёртывании используйте только доверенные файлы модели. Для стенда достаточно одного процесса Uvicorn и CPU, стоимость подписки равна нулю.
