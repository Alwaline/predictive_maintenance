from typing import Any

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool, CatBoostRegressor
from pandas import DataFrame
from scipy.stats import norm

from src.config import EDGES, COST_MATRIX, SCALE
from src.desicion import DECISIONS


def get_validation_last(df: pd.DataFrame) -> pd.DataFrame:
    df_last = df.groupby("vehicle_id").tail(1)
    return df_last


def build_train_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    df_filter = filter_df(df)
    X = df_filter.drop(columns=["class_label", "vehicle_id", "in_study_repair", "length_of_study_time_step", "tte"])
    y = df_filter["class_label"]
    sizes = df_filter.groupby("vehicle_id").transform("size")
    groups = df_filter["vehicle_id"]
    return X, y, groups, 1 / sizes


def build_val_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df_last = get_validation_last(df)
    X = df_last.drop(columns=["class_label", "vehicle_id"])
    y = df_last["class_label"]
    groups = df_last["vehicle_id"]
    return X, y, groups


def build_pool(data, label, cat_features=None, weights=None):
    return catboost.Pool(data=data, label=label, cat_features=cat_features, weight=weights)


def build_train_pool(df: pd.DataFrame) -> tuple[catboost.Pool, pd.Series]:
    cat_features = get_cat_features(df)
    X, y, groups, weights = build_train_table(df)
    pool = build_pool(X, y, cat_features)
    return pool, groups


def get_cat_features(df: DataFrame) -> Any:
    return df.select_dtypes(str).columns.tolist()


def build_val_pool(df: pd.DataFrame) -> tuple[catboost.Pool, pd.Series]:
    cat_features = get_cat_features(df)
    X, y, groups = build_val_table(df)
    pool = build_pool(X, y, cat_features)
    return pool, groups


def train_catboost(model_class: type[catboost.CatBoost], pool_tr: catboost.Pool, pool_val: catboost.Pool | None = None,
                   use_best_model=False, **params):
    model = model_class(**params)

    model.fit(pool_tr, eval_set=pool_val, use_best_model=use_best_model)

    return model


def probs(f, s=SCALE):
    cdf = norm.cdf((np.log(EDGES) - f[:, None]) / s)
    cdf = np.c_[np.zeros(f.shape[0]), cdf, np.ones(f.shape[0])]
    return np.diff(cdf, axis=1)[:, ::-1]


def build_subtable_surv(df: pd.DataFrame):
    tte = df["tte"]
    event = df["in_study_repair"].astype(bool)
    return tte, event


def filter_df(df: DataFrame) -> DataFrame:
    return df[df["class_label"] >= 0].reset_index(drop=True)


def build_train_table_surv(df: DataFrame):
    X = df.drop(columns=["class_label", "vehicle_id", "in_study_repair", "length_of_study_time_step", "tte"])
    y = df["class_label"]
    groups = df["vehicle_id"]
    sizes = df.groupby("vehicle_id").transform("size")
    return X, y, groups, 1 / sizes


def build_train_pool_surv(df: pd.DataFrame) -> tuple[catboost.Pool, pd.Series, pd.Series]:
    cat_features = get_cat_features(df)
    X, y, groups, weights = build_train_table_surv(df)
    tte, event = build_subtable_surv(df)
    label = np.c_[tte, np.where(event, tte, -1)]
    pool = build_pool(X, label, cat_features)
    return pool, y, groups


def build_val_pool_surv(df: pd.DataFrame) -> tuple[catboost.Pool, pd.Series, pd.Series]:
    cat_features = get_cat_features(df)
    X, y, groups, weights = build_train_table_surv(df)
    tte, event = build_subtable_surv(df)
    label = np.c_[tte, np.where(event, tte, -1)]
    pool = build_pool(X, label, cat_features)
    return pool, y, groups


def build_val_pool_surv(df: pd.DataFrame) -> tuple[catboost.Pool, pd.Series, pd.Series]:
    cat_features = get_cat_features(df)
    X, y, groups = build_val_table(df)
    i = 4 - y
    edges = np.c_[0, *EDGES, -1].flatten()
    label = np.c_[edges[i], edges[i + 1]]
    pool = build_pool(X, label, cat_features)
    return pool, y, groups


def predict_class(f, s) -> tuple[np.ndarray, np.ndarray]:
    p = probs(f, s)
    y_pred = (p @ COST_MATRIX).argmin(1).reshape(-1, 1)
    return y_pred, p


def model_predict(model: catboost.CatBoost, pool: catboost.Pool) -> np.ndarray:
    y_pred = model.predict(pool)
    if isinstance(model, catboost.CatBoostRegressor):
        y_pred, _ = predict_class(y_pred, SCALE)
    return y_pred


class CatBoostClf:
    def __init__(self, decision, **params):
        self.m = CatBoostClassifier(loss_function="MultiClass", **params)
        self.decide = DECISIONS[decision]

    def fit(self, X, meta, weights=None):
        ok = (meta["class_label"] >= 0).to_numpy()
        pool = Pool(
            X[ok],
            meta.loc[ok, "class_label"],
            cat_features=get_cat_features(X),
            weight=None if weights is None else weights[ok]
        )
        self.m.fit(pool)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(Pool(X, cat_features=get_cat_features(X)))

    def predict(self, X):
        return self.decide(self.predict_proba(X))


class CatBoostATF:
    def __init__(self, decision, scale=SCALE, **params):
        self.scale = scale
        loss = f"SurvivalAft:dist=Normal;scale={SCALE}"
        self.m = CatBoostRegressor(loss_function=loss, eval_metric=loss, **params)
        self.decide = DECISIONS[decision]

    def fit(self, X, meta, weights=None):
        label = np.c_[meta["tte"], np.where(meta["in_study_repair"], meta["tte"], -1)]
        pool = Pool(X, label, cat_features=get_cat_features(X), weight=weights)
        self.m.fit(pool)
        return self

    def predict_proba(self, X):
        f = self.m.predict(
            Pool(X, cat_features=get_cat_features(X)),
            prediction_type="RawFormulaVal"
        )
        return probs(f, self.scale)

    def predict(self, X):
        return self.decide(self.predict_proba(X))


MODELS = {"clf": CatBoostClf, "atf": CatBoostATF}
