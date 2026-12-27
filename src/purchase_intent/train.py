# !TODO - изменить для собственного обучения модели

"""Обучение модели намерения покупки: валидация данных, обучение, запись в MLflow, регистрация и гейт.

Запуск:
  MLFLOW_TRACKING_URI=http://mlflow.localhost uv run python -m purchase_intent.train

Новая версия всегда получает алиас challenger. Алиас champion она получает, только если
PR-AUC на отложенной выборке лучше, чем у текущего champion на MIN_GAIN (или champion ещё нет).
"""

import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from purchase_intent.features import add_features

DATA_PATH = Path(os.getenv("DATA_PATH", "data/online_shoppers_intention.csv"))
MODEL_NAME = os.getenv("MODEL_NAME", "purchase-intent")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "purchase-intent-training")
MIN_GAIN = float(os.getenv("GATE_MIN_GAIN", "0.005"))
SEED = 42
SKOPS_TRUSTED = [
    "numpy.dtype",
    "sklearn.compose._column_transformer._RemainderColsList",
    "purchase_intent.features.add_features",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]
TARGET = "Revenue"
THRESHOLD = 0.27

FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

LOG_COLS = [
    "Administrative",
    "ProductRelated",
    "Administrative_avg_time",
    "Informational_avg_time",
    "ProductRelated_avg_time",
]

NUM_COLS = ["ExitRates"]

CAT_COLS = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

BIN_COLS = [
    "Weekend",
    "has_PageValues",
    "has_Informational",
    "has_SpecialDay",
    "has_BounceRates",
]

LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.05"))
MAX_DEPTH = int(os.getenv("MAX_DEPTH", "6"))

HGB_PARAMS = {
    "learning_rate": LEARNING_RATE,
    "max_depth": MAX_DEPTH,
    "random_state": SEED,
}


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"в данных нет колонок: {sorted(missing)}")
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) < 1000:
        raise ValueError(f"слишком мало строк: {len(df)}")
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"неожиданные значения таргета: {df[TARGET].unique()[:5]}")
    return df


def make_preprocessor():
    log_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ]
    )

    num_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=0.01,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("log_num", log_pipeline, LOG_COLS),
            ("num", num_pipeline, NUM_COLS),
            ("cat", categorical_pipeline, CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ],
        remainder="drop",
    )


def build_pipeline() -> Pipeline:
    fe = FunctionTransformer(add_features)
    pipeline = Pipeline(
        [
            ("fe", fe),
            ("preprocessing", make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(**HGB_PARAMS)),
        ]
    )
    return pipeline


def champion_pr_auc(client: MlflowClient) -> tuple[str | None, float | None]:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None, None
    return mv.version, client.get_run(mv.run_id).data.metrics.get("pr_auc")


def main() -> dict:
    df = load_and_validate(DATA_PATH)
    data_md5 = hashlib.md5(DATA_PATH.read_bytes()).hexdigest()
    features = FEATURES
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED
    )

    pipeline = build_pipeline().fit(x_train, y_train)
    proba = pipeline.predict_proba(x_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, proba))
    # precision, recall, thresholds = precision_recall_curve(y_test, proba)
    roc_auc = float(roc_auc_score(y_test, proba))
    # threshold = float(thresholds[recall[:-1] >= 0.70].max()) # !TODO сделать, чтобы обучение моделей производилось не по заранее заданному трешхолду, а по метрикам
    threshold = THRESHOLD
    predicted = (proba >= threshold).astype(int)

    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    with mlflow.start_run() as run:
        metadata = {
            "features": features,
            "threshold": round(threshold, 4),
            "n_train": len(x_train),
            "data_rows": len(df),
            "sklearn": sklearn.__version__,
        }
        mlflow.log_params(
            {
                "learning_rate": LEARNING_RATE,
                "max_depth": MAX_DEPTH,
                "model": "HistGradientBoostingClassifier",
                "seed": SEED,
                "data": str(DATA_PATH),
                "data_md5": data_md5,
                "threshold": threshold,
            }
        )
        mlflow.log_metrics({"pr_auc": pr_auc, "roc_auc": roc_auc})
        mlflow.log_dict(metadata, "metadata.json")

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predicted,
            ax=ax,
            display_labels=["no_purchase", "purchase"],
            cmap="Blues",
        )
        ax.set_title(f"Confusion matrix, threshold={threshold}")

        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=SKOPS_TRUSTED,
        )
        version = info.registered_model_version

    old_version, old_pr_auc = champion_pr_auc(client)
    promoted = old_pr_auc is None or pr_auc > old_pr_auc + MIN_GAIN
    client.set_registered_model_alias(MODEL_NAME, "challenger", version)
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, "champion", version)

    result = {
        "run_id": run.info.run_id,
        "version": version,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "champion_before": old_version,
        "champion_pr_auc_before": old_pr_auc,
        "promoted": promoted,
    }
    print(json.dumps(result, ensure_ascii=False))
    xcom = Path("/airflow/xcom")
    if xcom.is_dir():
        (xcom / "return.json").write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    main()
