from typing import Any

import pandas as pd
import catboost
from pandas import DataFrame


def get_validation_last(df: pd.DataFrame) -> pd.DataFrame:
    df_last = df.groupby("vehicle_id").tail(1)

    assert df_last.shape[0] == df["vehicle_id"].nunique()

    return df_last


def build_train_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    df_filter = df[df["class_label"] >= 0].reset_index(drop=True)
    X = df_filter.drop(columns=["class_label", "vehicle_id", "in_study_repair", "length_of_study_time_step", "tte"])
    y = df_filter["class_label"]
    sizes = df_filter.groupby("vehicle_id").transform("size")
    groups = df_filter["vehicle_id"]
    assert X.shape[0] == y.shape[0] == sizes.shape[0] == groups.shape[0]
    return X, y, groups, 1 / sizes


def build_eval_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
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
    X, y, groups = build_eval_table(df)
    pool = build_pool(X, y, cat_features)
    return pool, groups

def train_catboost(model_class: type[catboost.CatBoost], pool_tr: catboost.Pool, pool_val: catboost.Pool|None=None, use_best_model=False, **params):
    model = model_class(**params)

    model.fit(pool_tr, eval_set=pool_val, use_best_model=use_best_model)

    return model

