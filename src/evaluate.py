import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import classification_report, confusion_matrix

from src.config import COST_MATRIX
from src.modeling import model_predict


def evaluate_cost(y_true, y_pred):
    cost = COST_MATRIX[y_true, y_pred]
    return cost.sum(), cost


def recalc_cost(y_true, y_pred, w, new_count_class) -> tuple[float, np.ndarray]:
    _, cost = evaluate_cost(y_true, y_pred)

    averages = np.zeros(5)
    for class_label in range(0, 5):
        weights = None
        if class_label == 0:
            weights = w
        cost_mean = np.average(cost[y_true == class_label], weights=weights)
        averages[class_label] = cost_mean

    new_cost = averages * new_count_class
    return new_cost


def evaluate_metrics(y_true, y_pred, print_metrics=True):
    cost, _ = evaluate_cost(y_true, y_pred[:, 0])
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    confusion = confusion_matrix(y_true, y_pred)
    if print_metrics:
        print("Predictive cost:", cost)
        print("Classification report:\n", classification_report(y_true, y_pred, zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    return cost, report, confusion


def evaluate_catboost(model, pool: Pool, y_true, print_metrics=False):
    y_pred = model_predict(model, pool)
    return evaluate_metrics(y_true, y_pred, print_metrics=print_metrics)


def eval_n_class(class_lable: int, y, print_metrics=False):
    ok = y >= 0
    cost, report, confusion = evaluate_metrics(y[ok], np.full(y[ok].shape, class_lable).reshape(-1, 1),
                                               print_metrics=print_metrics)
    return cost, report, confusion


if __name__ == "__main__":
    evaluate_cost(np.array([0, 0, 4]), np.array([1, 0, 0]))


def get_weights(y_true, time_step, df_val):
    bins = [-1, 50, 100, 150, 200, 300, np.inf]
    oof = pd.Series(time_step[y_true == 0])

    val_row = df_val.groupby("vehicle_id").tail(1)
    val = val_row[val_row["class_label"] == 0]["time_step"]

    oof_bin = pd.cut(oof, bins)
    val_bin = pd.cut(val, bins)

    oof_share = oof_bin.value_counts(normalize=True)
    val_share = val_bin.value_counts(normalize=True)

    bin_weight = val_share / oof_share

    w = oof_bin.map(bin_weight).astype(float)
    return w
