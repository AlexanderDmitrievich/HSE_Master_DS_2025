# ML_OPS_семинар_1 (1).ipynb, ячейки 6, 8, 29 и 38: обучение, accuracy и MLflow.
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import joblib
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
STATE = Path(os.getenv("PROJECT_STATE", ROOT / "state" / "breast_cancer")).resolve()
THRESHOLD = 0.90
VERSIONS = ("baseline", "candidate")
EXPERIMENT = "breast-cancer-classification"
SEED = 42
FEATURE_COUNT = 30


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: list[FiniteFloat] = Field(min_length=FEATURE_COUNT, max_length=FEATURE_COUNT)


# Вход eval хранится как номер строки в закреплённой версии набора.
def prepare():
    dataset = load_breast_cancer()
    eval_file = (ROOT / "eval.jsonl").read_bytes()
    cases = [json.loads(line) for line in eval_file.splitlines()]
    held_out = {case["row"] for case in cases if "row" in case}
    for case in cases:
        if "row" in case:
            case["input"] = {"features": dataset.data[case["row"]].tolist()}
    train = json.dumps({
        "features": [row.tolist() for i, row in enumerate(dataset.data) if i not in held_out],
        "target": [dataset.target_names[label] for i, label in enumerate(dataset.target) if i not in held_out],
    })
    evaluation = json.dumps(cases)
    code_files = ["pipeline.py", "app.py", "requirements.txt", "dags/breast_cancer.py"]
    code = b"\n".join((ROOT / name).read_bytes() for name in code_files)
    git_commit, git_dirty = "archive", False
    if shutil.which("git"):
        git = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        if git.returncode == 0:
            git_commit = git.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True
            )
            git_dirty = bool(status.stdout.strip())
    return {
        "train": train,
        "dataset": "sklearn.datasets.load_breast_cancer",
        "eval_file_sha256": hashlib.sha256(eval_file).hexdigest(),
        "eval": evaluation,
        "train_sha256": hashlib.sha256(train.encode()).hexdigest(),
        "eval_sha256": hashlib.sha256(evaluation.encode()).hexdigest(),
        "code_sha256": hashlib.sha256(code).hexdigest(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


# ML_OPS_семинар_1 (1).ipynb, ячейка 26: настраиваем Tracking; SQLite добавлен для Registry.
def tracking():
    import mlflow

    STATE.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{STATE / 'mlflow.db'}"))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STATE / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


# ML_OPS_семинар_1 (1).ipynb, ячейки 6, 8, 29, 38: обучаем обе версии и сохраняем результаты.
def evaluate(inputs, offline=False, command="python pipeline.py", shifted=False):
    train = json.loads(inputs["train"])
    cases = json.loads(inputs["eval"])
    labels = ["benign", "malignant", "invalid"]
    metadata = {key: value for key, value in inputs.items() if key not in ("train", "eval")}
    metadata["python"] = platform.python_version()
    packages = ["scikit-learn", "numpy", "scipy", "joblib", "fastapi", "pydantic"]
    metadata["packages"] = {name: version(name) for name in packages}
    if not offline:
        mlflow = tracking()
        metadata["packages"]["mlflow"] = version("mlflow")
    folder = STATE / "evaluations" / uuid4().hex
    folder.mkdir(parents=True)
    models = {
        "baseline": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "candidate": GradientBoostingClassifier(random_state=SEED),
    }
    for name, model in models.items():
        model.fit(train["features"], train["target"])
        rows = []
        for case in cases:
            try:
                features = PredictRequest.model_validate(case["input"]).features
            except ValidationError:
                prediction = "invalid"
            else:
                # Имитируем ошибку поставщика данных: признаки пришли в обратном порядке.
                if shifted:
                    features = features[::-1]
                prediction = str(model.predict([features])[0])
            rows.append({**case, "predicted": prediction})
        expected = [row["expected"] for row in rows]
        predicted = [row["predicted"] for row in rows]
        valid = [row for row in rows if row["category"] != "invalid"]
        accuracy = float(accuracy_score(
            [row["expected"] for row in valid], [row["predicted"] for row in valid],
        ))
        invalid_ok = all(row["expected"] == row["predicted"] for row in rows if row["category"] == "invalid")
        params = dict(seed=SEED, threshold=THRESHOLD, command=command,
                      features="wdbc-30-v1", shifted=shifted)
        if name == "baseline":
            params.update(model="LogisticRegression", preprocessing="StandardScaler",
                          C=1.0, max_iter=1000, solver="lbfgs")
        else:
            params.update(model="GradientBoostingClassifier", preprocessing="none",
                          **{k: v for k, v in model.get_params().items() if v is not None})
        report = {
            "version": name, "accuracy": accuracy, "invalid_ok": invalid_ok, "params": params, "lineage": metadata,
            "labels": labels,
            "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
            "cases": rows, "run_id": None,
        }
        joblib.dump(model, folder / f"{name}.joblib")
        report["model_sha256"] = hashlib.sha256((folder / f"{name}.joblib").read_bytes()).hexdigest()
        if not offline:
            with mlflow.start_run(run_name=name) as run:
                report["run_id"] = run.info.run_id
                report["experiment_id"] = run.info.experiment_id
                mlflow.log_params(params)
                mlflow.log_metric("accuracy", accuracy)
                mlflow.set_tags({key: str(value) for key, value in metadata.items() if key != "packages"})
                mlflow.log_dict(report, "eval.json")
                mlflow.sklearn.log_model(model, "model", pip_requirements=[
                    f"{package}=={metadata['packages'][package]}"
                    for package in ("scikit-learn", "numpy", "scipy", "joblib")
                ])
        (folder / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"{name}: accuracy={accuracy:.4f}, run_id={report['run_id']}", flush=True)
    return str(folder)


# Новое: общий порог для CLI, Airflow и CI.
def validate(folder, selected):
    report = json.loads((Path(folder) / f"{selected}.json").read_text())
    if report["accuracy"] < THRESHOLD:
        raise ValueError(f"{selected}: {report['accuracy']:.4f} < {THRESHOLD:.4f}; выпуск заблокирован")
    if not report["invalid_ok"]:
        raise ValueError(f"{selected}: невалидный ввод принят; выпуск заблокирован")
    print(f"{selected}: gate PASS", flush=True)
    return selected


# ML_OPS_семинар_1 (1).ipynb, ячейки 38–39: используем URI модели; Registry добавлен после gate.
def publish(folder, selected):
    validate(folder, selected)
    folder = Path(folder)
    report = json.loads((folder / f"{selected}.json").read_text())
    registry_version = None
    if report["run_id"]:
        mlflow = tracking()
        model = mlflow.register_model(f"runs:/{report['run_id']}/model", EXPERIMENT)
        registry_version = str(model.version)
    # Новое: новый каталог на каждый выпуск и атомарное переключение active.
    release_id = uuid4().hex
    release = STATE / "releases" / release_id
    release.mkdir(parents=True)
    shutil.copyfile(folder / f"{selected}.joblib", release / "model.joblib")
    report.update(release_id=release_id, registry_version=registry_version)
    (release / "release.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    pointer = STATE / f".active-{release_id}"
    pointer.write_text(release_id)
    pointer.replace(STATE / "active")
    print(f"publish: {release} registry_version={registry_version}", flush=True)
    return str(release)


# ML_OPS_семинар_2 (1).ipynb, ячейки 31 и 33: этапы запускаются одной командой.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS, default="candidate")
    parser.add_argument("--offline", action="store_true", help="Локальный прогон без MLflow")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--shifted", action="store_true", help="Имитировать ошибку порядка признаков")
    args = parser.parse_args()
    command = f"python pipeline.py --version {args.version}"
    command += " --offline" if args.offline else ""
    command += " --gate-only" if args.gate_only else ""
    command += " --shifted" if args.shifted else ""
    folder = evaluate(prepare(), offline=args.offline, command=command, shifted=args.shifted)
    try:
        if args.gate_only:
            validate(folder, args.version)
        else:
            publish(folder, args.version)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
