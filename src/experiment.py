import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame

from src.config import COST_MATRIX, LABELS
from src.data import load_flattened_data
from src.desicion import DECISIONS
from src.evaluate import evaluate_cost
from src.modeling import MODELS
from src.features import FEATURES, get_train_class
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold


@dataclass
class ExperimentConfig:
    name: str
    features: list
    model: str
    decision: str = "min_cost"
    model_params: dict = field(default_factory=dict)
    use_weights: bool = False

def build_X(df, features_keys) -> pd.DataFrame:
    blocks = [FEATURES[f]() for f in features_keys]
    return pd.concat([b.transform(df) for b in blocks], axis=1)

def run(cfg, df, df_val=None, select_seed=42):
    X = build_X(df, cfg.features)
    w = None
    if cfg.use_weights:
        w = (1 / df.groupby("vehicle_id").transform("size"))

    if df_val is None:
        result = proceed_train(X, cfg, df, w, select_seed)
        return result

    result = proceed_val(X, cfg, df, df_val, w)
    return result

def get_metrics(y_true, y_proba, decision):
    y_pred = DECISIONS[decision](y_proba)

    cost = COST_MATRIX[y_true, y_pred].sum()
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    distribution = cm.sum(axis=1)
    dist_pred = cm.sum(axis=0)

    row = {
        "total_cost": cost,
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
    }

    for c in LABELS:
        row[f"P{c}"] = report[str(c)]["precision"]
        row[f"R{c}"] = report[str(c)]["recall"]
        row[f"F{c}"] = report[str(c)]["f1-score"]

    meta = {
        "cm": cm,
        "pred": y_pred,
        "pred_proba": y_proba,
        "true": y_true,
        "dist_true": distribution,
        "dist_true_percent": distribution / distribution.sum(),
        "dist_pred": dist_pred,
        "dist_pred_percent": dist_pred / dist_pred.sum(),
        "error_2": cm[4][:-1].sum() / cm[4].sum(),  # за ошибку второго рода возьму пропуск класс 4
        "error_1": cm[0][1:].sum() / cm[0].sum(),  # за ошибку первого рода возьму пропуск класса 0
        "error_cost_matrix": cm * COST_MATRIX,
    }

    return row, meta


def proceed_val(X: DataFrame, cfg, df, df_val, w: Any | None) -> dict:
    time_start = time.perf_counter()
    model = MODELS[cfg.model](decision=cfg.decision, **cfg.model_params).fit(X, df, w)

    X_val = build_X(df_val, cfg.features)
    last = df_val.groupby("vehicle_id").tail(1).index
    y_true = df_val.loc[last, "class_label"].to_numpy()
    y_proba= model.predict_proba(X_val.loc[last])

    rows = []

    result = {
        "rows": rows,
        "meta": {},
    }
    time_end = time.perf_counter()
    for des in DECISIONS:
        row, meta = get_metrics(y_true, y_proba, des)
        row["name"] = cfg.name
        row["model"] = cfg.model
        row["decision"] = des
        row["features"] = cfg.features
        row["time"] = time_end - time_start
        rows.append(row)
        result["meta"][des] = meta
        meta["time_step"] = df_val.loc[last, "time_step"].to_numpy()

    return result


def proceed_train(X: DataFrame, cfg, df, w: Any | None, select_seed=42) -> dict:
    time_start = time.perf_counter()
    vehicle_ids = df["vehicle_id"].to_numpy()
    oof_proba = np.zeros((vehicle_ids.max() + 1, 5))
    trues = np.full(vehicle_ids.max() + 1, -1)
    sgkf = StratifiedGroupKFold(n_splits=5, random_state=None)


    time_steps = np.full(vehicle_ids.max() + 1, np.nan)

    for train_idx, val_idx in sgkf.split(X, df["class_label"], groups=vehicle_ids):
        weights = None if w is None else w[train_idx]
        X_tr = X.iloc[train_idx]
        meta_tr = df.iloc[train_idx]
        model = MODELS[cfg.model](decision=cfg.decision, **cfg.model_params).fit(X_tr, meta_tr, weights)

        X_val = X.iloc[val_idx]
        y_val = df.iloc[val_idx]["class_label"]

        vehicle_val = vehicle_ids[val_idx]
        vehicles = np.unique(vehicle_val)

        rgn = np.random.RandomState(select_seed)
        samples_idx = [rgn.choice(val_idx[vehicle_val == g]) for g in vehicles]


        samples_val = X_val.loc[samples_idx]  # Индекс - стандартный последовательный RangeIndex(step=1),
        y_samples_val = y_val.loc[samples_idx]  # поэтому можно loc

        known = y_samples_val >= 0
        oof_proba[vehicles[known]] = model.predict_proba(samples_val[known])
        trues[vehicles] = y_samples_val
        time_steps[vehicles] = df.loc[samples_idx, "time_step"]

    y_proba = oof_proba[np.unique(vehicle_ids), :]
    y_true = trues[np.unique(vehicle_ids)]
    time_steps = time_steps[np.unique(vehicle_ids)]

    known = y_true >= 0

    rows = []

    result = {
        "rows": rows,
        "meta": {},
    }
    time_end = time.perf_counter()
    for des in DECISIONS:
        row, meta = get_metrics(y_true[known], y_proba[known], des)
        row["name"] = cfg.name
        row["model"] = cfg.model
        row["decision"] = des
        row["features"] = cfg.features
        row["exclude"] = (1 - (known).mean()) * 100
        row["time"] = time_end - time_start
        rows.append(row)
        result["meta"][des] = meta
        meta["time_step"]  = time_steps[known]

    return result


if __name__ == "__main__":
    df_tr = load_flattened_data("train")
    df_tr = get_train_class(df_tr, return_df=True)
    df_val = load_flattened_data("validation")

    cfgs = [
        ExperimentConfig(name='1', features=['counter'], model='clf', decision='argmax',
                         model_params={'random_state': 42, 'iterations': 100, 'verbose': 0, "task_type": "GPU"}, use_weights=False),

    ]

    results = [run(c, df_tr) for c in cfgs]

    print(pd.DataFrame([row for res in results for row in res["rows"]]).to_string())
