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

def run(cfg, df, df_val=None):
    X = build_X(df, cfg.features)
    w = None
    if cfg.use_weights:
        w = (1 / df.groupby("vehicle_id").transform("size"))

    if df_val is None:
        result = proceed_train(X, cfg, df, w)
        return result

    result = proceed_val(X, cfg, df, df_val, w)
    return result


def proceed_val(X: DataFrame, cfg, df, df_val, w: Any | None) -> dict:
    model = MODELS[cfg.model](decision=cfg.decision, **cfg.model_params).fit(X, df, w)

    X_val = build_X(df_val, cfg.features)
    last = df_val.groupby("vehicle_id").tail(1).index
    y_val = df_val.loc[last, "class_label"].to_numpy()
    y_pred_val = model.predict(X_val.loc[last])

    cost_val = COST_MATRIX[y_val, y_pred_val].sum()
    report_val = classification_report(y_val, y_pred_val, labels=LABELS, output_dict=True, zero_division=0)
    cm_val = confusion_matrix(y_val, y_pred_val, labels=LABELS)

    distribution_val = cm_val.sum(axis=1)
    dist_pred_val = cm_val.sum(axis=0)

    row_val = {
        "name": cfg.name,
        "model": cfg.model,
        "decision": cfg.decision,
        "features": cfg.features,
        "total_cost": cost_val,
        "accuracy": report_val["accuracy"],
        "macro_precision": report_val["macro avg"]["precision"],
        "macro_recall": report_val["macro avg"]["recall"],
        "macro_f1": report_val["macro avg"]["f1-score"],
    }

    for c in LABELS:
        row_val[f"P{c}"] = report_val[str(c)]["precision"]
        row_val[f"R{c}"] = report_val[str(c)]["recall"]
        row_val[f"F{c}"] = report_val[str(c)]["f1-score"]

    result = {
        "row": row_val,
        "meta_val": {
            "cm": cm_val,
            "pred": y_pred_val,
            "true": y_val,
            "dist_true": distribution_val,
            "dist_true_percent": distribution_val / distribution_val.sum(),
            "dist_pred": dist_pred_val,
            "dist_pred_percent": dist_pred_val / dist_pred_val.sum(),
            "error_2": cm_val[4][:-1].sum() / cm_val[4].sum(),  # за ошибку второго рода возьму пропуск класс 4
            "error_1": cm_val[0][1:].sum() / cm_val[0].sum(),  # за ошибку первого рода возьму пропуск класса 0
            "error_cost_matrix": cm_val * COST_MATRIX,
        }
    }
    return result


def proceed_train(X: DataFrame, cfg, df, w: Any | None) -> dict:
    vehicle_ids = df["vehicle_id"].to_numpy()
    oof = np.full(vehicle_ids.max() + 1, -1)
    trues = np.full(vehicle_ids.max() + 1, -1)
    sgkf = StratifiedGroupKFold(n_splits=5, random_state=None)

    for train_idx, val_idx in sgkf.split(X, df["class_label"], groups=vehicle_ids):
        weights = None if w is None else w[train_idx]
        X_tr = X.iloc[train_idx]
        meta_tr = df.iloc[train_idx]
        model = MODELS[cfg.model](decision=cfg.decision, **cfg.model_params).fit(X_tr, meta_tr, weights)

        X_val = X.iloc[val_idx]
        y_val = df.iloc[val_idx]["class_label"]

        vehicle_val = vehicle_ids[val_idx]
        vehicles = np.unique(vehicle_val)

        rgn = np.random.RandomState(42)
        samples_idx = [rgn.choice(val_idx[vehicle_val == g]) for g in vehicles]

        samples_val = X_val.loc[samples_idx]  # Индекс - стандартный последовательный RangeIndex(step=1),
        y_samples_val = y_val.loc[samples_idx]  # поэтому можно loc

        known = y_samples_val >= 0

        y_pred = model.predict(samples_val[known])
        oof[vehicles[known]] = y_pred
        trues[vehicles] = y_samples_val

    pred = oof[np.unique(vehicle_ids)]
    true = trues[np.unique(vehicle_ids)]

    known = pred >= 0

    cost, _ = evaluate_cost(true[known], pred[known])
    report = classification_report(true[known], pred[known], labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(true[known], pred[known], labels=LABELS)

    distribution = cm.sum(axis=1)
    dist_pred = cm.sum(axis=0)

    row = {
        "name": cfg.name,
        "model": cfg.model,
        "decision": cfg.decision,
        "features": cfg.features,
        "exclude": (1 - (true >= 0).mean()) * 100,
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

    result = {
        "row": row,
        "meta_tr": {
            "cm": cm,
            "pred": pred,
            "true": true,
            "dist_true": distribution,
            "dist_true_percent": distribution / distribution.sum(),
            "dist_pred": dist_pred,
            "dist_pred_percent": dist_pred / dist_pred.sum(),
            "error_2": cm[4][:-1].sum() / cm[4].sum(),  # за ошибку второго рода возьму пропуск класс 4
            "error_1": cm[0][1:].sum() / cm[0].sum(),  # за ошибку первого рода возьму пропуск класса 0
            "error_cost_matrix": cm * COST_MATRIX,
        }
    }
    return result


if __name__ == "__main__":
    df_tr = load_flattened_data("train")
    df_tr = get_train_class(df_tr, return_df=True)
    df_val = load_flattened_data("validation")

    cfgs = [
        ExperimentConfig(name='1', features=['counter'], model='clf', decision='argmax',
                         model_params={'random_state': 42, 'iterations': 100, 'verbose': 0}, use_weights=False),
        ExperimentConfig(name='1', features=['counter'], model='clf', decision='argmax',
                         model_params={'random_state': 42, 'iterations': 100, 'verbose': 0}, use_weights=False),
        ExperimentConfig(name='1', features=['counter'], model='clf', decision='argmax',
                         model_params={'random_state': 42, 'iterations': 100, 'verbose': 0}, use_weights=False),

    ]

    results = [run(c, df_tr) for c in cfgs]

    print(pd.DataFrame([row["row"] for row in results]).to_string())
