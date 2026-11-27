"""Pipeline Prefect : tasks et flows du projet MLOps."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

PYTHON = sys.executable  # le python du venv actif
MAIN_PY = "main.py"
MODEL_PATH = Path("models/model.joblib")
# Qualité et sécurité : uniquement nos fichiers (sinon le scan est très long)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def _run(cmd):
    """Exécute une commande ; la task échoue si la commande échoue."""
    get_run_logger().info("Exécution : %s", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec


# ---------- Tasks données / modèle ----------
@task(name="install-dependencies")
def install_dependencies():
    _run([PYTHON, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="prepare-data")
def prepare_data():
    _run([PYTHON, MAIN_PY, "--prepare"])


@task(name="train-model")
def train_model():
    _run([PYTHON, MAIN_PY, "--train"])


@task(name="save-model")
def save_model():
    """Le modèle est sauvegardé par --train : on vérifie sa présence."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} absent après l'entraînement")
    get_run_logger().info("Modèle sauvegardé : %s", MODEL_PATH)


@task(name="load-model")
def load_model():
    _run([PYTHON, MAIN_PY, "--load"])


@task(name="evaluate-model")
def evaluate_model():
    _run([PYTHON, MAIN_PY, "--evaluate"])


# ---------- Tasks suivi du code ----------
@task(name="format-code")
def format_code():
    _run([PYTHON, "-m", "black", *CODE_FILES])


@task(name="quality-code")
def quality_code():
    _run([PYTHON, "-m", "flake8", "--max-line-length=100", *CODE_FILES])


@task(name="security-code")
def security_code():
    _run([PYTHON, "-m", "bandit", "-ll", *CODE_FILES])


@task(name="unit-tests")
def unit_tests():
    _run([PYTHON, "-m", "pytest", "tests/", "-v"])


# ---------- Flows ----------
@flow(name="code", log_prints=True)
def flow_code():
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train():
    prepare_data()
    train_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    load_model()
    evaluate_model()


@flow(name="all", log_prints=True)
def flow_all():
    install_dependencies()
    flow_code()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


FLOWS = {
    "code": flow_code,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
