from dataclasses import dataclass, field
import pandas as pd
from src.config import COST_MATRIX, LABELS
from src.data import load_flattened_data
from src.desicion import DECISIONS
from src.modeling import MODELS
from src.features import FEATURES, get_train_class
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix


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

def run(cfg, df_tr, df_val):
    X_tr = build_X(df_tr, cfg.features)
    w = None
    if cfg.use_weights:
        w = (1 / df_tr.groupby("vehicle_id").transform("size"))

    model = MODELS[cfg.model](decision=cfg.decision,**cfg.model_params).fit(X_tr, df_tr, w)

    last_tr = df_tr.groupby("vehicle_id").tail(1)
    ok = last_tr["class_label"] >= 0
    l_idx = last_tr.index[ok]
    y_tr = df_tr.loc[l_idx, "class_label"].to_numpy()
    pred_tr = DECISIONS[cfg.decision](model.predict_proba(X_tr.loc[l_idx]))

    cost_tr = COST_MATRIX[y_tr, pred_tr].sum()
    rep_tr = classification_report(y_tr, pred_tr, labels=LABELS, output_dict=True, zero_division=0)
    cm_tr = confusion_matrix(y_tr, pred_tr, labels=LABELS)

    X_val = build_X(df_val, cfg.features)
    last = df_val.groupby("vehicle_id").tail(1).index
    y = df_val.loc[last, "class_label"].to_numpy()
    pred = DECISIONS[cfg.decision](model.predict_proba(X_val.loc[last]))

    cost = COST_MATRIX[y, pred].sum()
    rep = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)

    row = {
        "name": cfg.name,
        "model": cfg.model,
        "decision": cfg.decision,
        "features": cfg.features,

        "total_cost_tr": cost_tr,
        "accuracy_tr": rep_tr["accuracy"],
        "macro_precision_tr": rep_tr["macro avg"]["precision"],
        "macro_recall_tr": rep_tr["macro avg"]["recall"],
        "macro_f1_tr": rep_tr["macro avg"]["f1-score"],
    }

    for c in LABELS:
        row[f"P{c}"] = rep_tr[str(c)]["precision"]
        row[f"R{c}"] = rep_tr[str(c)]["recall"]
        row[f"F{c}"] = rep_tr[str(c)]["f1-score"]

    row.update({
        "total_cost_val": cost,
        "accuracy_val": rep["accuracy"],
        "macro_precision_val": rep["macro avg"]["precision"],
        "macro_recall_val": rep["macro avg"]["recall"],
        "macro_f1_val": rep["macro avg"]["f1-score"],
    })

    for c in LABELS:
        row[f"P{c}"] = rep[str(c)]["precision"]
        row[f"R{c}"] = rep[str(c)]["recall"]
        row[f"F{c}"] = rep[str(c)]["f1-score"]

    return {
        "row": row,
        "cm_tr": cm_tr,
        "pred_tr": pred_tr,
        "cm_val": cm,
        "pred_val": pred
    }


if __name__ == "__main__":
    df_tr = load_flattened_data("train")
    df_tr = get_train_class(df_tr, return_df=True)
    df_val = load_flattened_data("validation")

    cfgs = [
        ExperimentConfig("counter, argmax", ["counter"], "clf", decision="argmax", model_params={"iterations": 100}),
        ExperimentConfig("counter, min_cost", ["counter"], "clf", decision="min_cost", model_params={"iterations": 100}),
        ExperimentConfig("counter_delta, argmax", ["counter"], "clf", decision="argmax", model_params={"iterations": 100}),
        ExperimentConfig("counter_delta, min_cost", ["counter", "counter_delta"], "clf", decision="min_cost", model_params={"iterations": 100}),
        ExperimentConfig("counter_rate, min_cost", ["counter", "counter_rate"], "clf", decision="min_cost", model_params={"iterations": 100}),
    ]
    print(pd.DataFrame([run(c, df_tr, df_val)["row"] for c in cfgs]).to_string())
