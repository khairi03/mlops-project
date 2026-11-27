"""Fonctions modulaires du pipeline ML (TMEAfrique)."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "TMEAfrique.csv"
PREPARED_PATH = Path("artifacts/data.joblib")
MODEL_PATH = Path("models/model.joblib")
TARGET = "DC_ENF"
# Colonnes exclues : identifiant, dates, et DATE_DC (fuite de la cible)
DROP_COLS = ["ID", "DATINF", "DATNAIS", "DATE_DC", "DATE_LAST_BIO"]
CATEGORICAL_COLS = ["SITE"]


def prepare_data(csv_path=DATA_PATH, test_size=0.2, random_state=42):
    """Charge le CSV, nettoie, encode, découpe en train/test et normalise.

    Retourne : X_train, X_test, y_train, y_test, scaler
    """
    df = pd.read_csv(csv_path, sep=";")
    df = df.dropna(subset=[TARGET])
    df = df.drop(columns=DROP_COLS, errors="ignore")
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    X = df.drop(columns=[TARGET]).astype(float)
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, scaler


def save_prepared_data(data, path=PREPARED_PATH):
    """Sauvegarde les données préparées (chaque étape est un process séparé)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)


def load_prepared_data(path=PREPARED_PATH):
    """Recharge les données préparées."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} introuvable : lance d'abord --prepare")
    return joblib.load(path)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForest (classes pondérées) et retourne le modèle."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et retourne un dictionnaire de métriques."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {accuracy:.4f}")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))
    return {"accuracy": accuracy}


def save_model(model, path=MODEL_PATH):
    """Sauvegarde le modèle avec joblib."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path=MODEL_PATH):
    """Charge un modèle sauvegardé."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} introuvable : lance d'abord --train")
    return joblib.load(path)
