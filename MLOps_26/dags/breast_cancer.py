# ML_OPS_семинар_2 (1).ipynb, ячейка 31: сохраняем порядок этапов; DAG Airflow добавлен по заданию.
import sys
from pathlib import Path

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context
from pendulum import datetime

# Новое: Airflow загружает DAG из отдельной папки.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline

# Airflow 2.10 ищет этот импорт при безопасном сканировании файлов DAG.


@dag(dag_id="breast_cancer_release", schedule=None, start_date=datetime(2025, 1, 1, tz="UTC"), catchup=False)
def breast_cancer_release():
    @task
    def prepare():
        return pipeline.prepare()

    @task
    def evaluate(inputs):
        config = get_current_context()["dag_run"].conf or {}
        selected = config.get("version", "candidate")
        if selected not in pipeline.VERSIONS:
            raise ValueError(f"Неизвестная версия: {selected}")
        shifted = config.get("shifted", False)
        folder = pipeline.evaluate(inputs, command=f"breast_cancer_release version={selected}", shifted=shifted)
        return {"folder": folder, "selected": selected}

    @task
    def validate(result):
        pipeline.validate(result["folder"], result["selected"])
        return result

    @task
    def publish(result):
        return pipeline.publish(result["folder"], result["selected"])

    publish(validate(evaluate(prepare())))


breast_cancer_release()
