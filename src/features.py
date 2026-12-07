import numpy as np
import pandas as pd
from scipy.stats import entropy

from src.config import EDGES, UNKNOWN_CLASS


def get_train_class(df: pd.DataFrame, return_df: bool = False) -> pd.DataFrame:
    if any(col not in df.columns for col in
           ["vehicle_id", "length_of_study_time_step", "time_step", "in_study_repair"]):
        raise ValueError("The dataframe must have columns \"vehicle_id\", \"length_of_study_time_step\", \"time_step\"")

    if not return_df:
        df = df.loc[:, ["vehicle_id", "length_of_study_time_step", "time_step", "in_study_repair"]]

    df = df.sort_values(["vehicle_id", "time_step"]).copy()

    df["tte"] = df["length_of_study_time_step"] - df["time_step"]

    df["class_label"] = np.where(
        ~df["in_study_repair"] & (df["tte"] <= EDGES[-1]),
        UNKNOWN_CLASS,
        (4 - np.searchsorted(EDGES, df["tte"]))
    )

    if return_df:
        return df
    return df[["class_label"]]


META = ["vehicle_id", "class_label", "tte", "in_study_repair", "length_of_study_time_step"]
COUNTER_COLS = ["171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0"]
HIST_COLS = [
    "167_0", "167_1", "167_2", "167_3", "167_4", "167_5", "167_6", "167_7", "167_8", "167_9", "272_0", "272_1",
    "272_2", "272_3", "272_4", "272_5", "272_6", "272_7", "272_8", "272_9", "291_0", "291_1", "291_2", "291_3",
    "291_4", "291_5", "291_6", "291_7", "291_8", "291_9", "291_10", "158_0", "158_1", "158_2", "158_3", "158_4",
    "158_5", "158_6", "158_7", "158_8", "158_9", "459_0", "459_1", "459_2", "459_3", "459_4", "459_5", "459_6",
    "459_7", "459_8", "459_9", "459_10", "459_11", "459_12", "459_13", "459_14", "459_15", "459_16", "459_17",
    "459_18", "459_19", "397_0", "397_1", "397_2", "397_3", "397_4", "397_5", "397_6", "397_7", "397_8", "397_9",
    "397_10", "397_11", "397_12", "397_13", "397_14", "397_15", "397_16", "397_17", "397_18", "397_19", "397_20",
    "397_21", "397_22", "397_23", "397_24", "397_25", "397_26", "397_27", "397_28", "397_29", "397_30", "397_31",
    "397_32", "397_33", "397_34", "397_35"]
CAT_COLS = ["Spec_0", "Spec_1", "Spec_2", "Spec_3", "Spec_4", "Spec_5", "Spec_6", "Spec_7"]

FEATURES = {}


class BaseBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[c for c in META if c in df.columns])


FEATURES["base"] = BaseBlock


class CounterBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[[c for c in COUNTER_COLS if c in df.columns]]


FEATURES["counter"] = CounterBlock


class HistBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[[c for c in HIST_COLS if c in df.columns]]


FEATURES["hist"] = HistBlock


class CategoryBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[[c for c in CAT_COLS if c in df.columns]]


FEATURES["category"] = CategoryBlock


class CounterDeltaBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("vehicle_id")
        dt = g[[c for c in COUNTER_COLS if c in df.columns]].diff()
        return dt.add_suffix("_delta")


FEATURES["counter_delta"] = CounterDeltaBlock


class CounterRateBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("vehicle_id")
        dt = g["time_step"].diff()
        dc = g[[c for c in COUNTER_COLS if c in df.columns]].diff()
        rate = dc.div(dt, axis=0)
        return rate.add_suffix("_rate")


FEATURES["counter_rate"] = CounterRateBlock


class StepsObsCounterBlock:
    def steps_since_obs(self, c):
        return c.groupby(c.notna().cumsum()).cumcount()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_cols = {}
        for c in [c for c in COUNTER_COLS if c in df.columns]:
            if c.endswith("_0") and df[c].isna().any():
                new_cols[c] = df.groupby("vehicle_id")[c].transform(self.steps_since_obs)
        return pd.DataFrame(new_cols).add_suffix("_steps_obs")


FEATURES["counter_steps_obs"] = StepsObsCounterBlock


class StepsObsHistBlock:
    def steps_since_obs(self, c):
        return c.groupby(c.notna().cumsum()).cumcount()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        new_cols = {}
        for c in [c for c in HIST_COLS if c in df.columns]:
            if c.endswith("_0") and df[c].isna().any():
                new_cols[c] = df.groupby("vehicle_id")[c].transform(self.steps_since_obs)
        return pd.DataFrame(new_cols).add_suffix("_steps_obs")


FEATURES["counter_steps_obs"] = StepsObsHistBlock


class NumStepsObsBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df.groupby("vehicle_id").cumcount() + 1).to_frame("num_steps_obs")


FEATURES["num_steps_obs"] = NumStepsObsBlock


class HistoryLenBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("vehicle_id")
        history_len = df["time_step"] - g["time_step"].transform("first")
        return history_len.to_frame("history_len")


FEATURES["history_len"] = HistoryLenBlock


class ObsDensityBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n_obs = NumStepsObsBlock().transform(df).iloc[:, 0]
        history_len = HistoryLenBlock().transform(df).iloc[:, 0]
        obs_density = n_obs.div(history_len.where(history_len > 0))
        return obs_density.to_frame("obs_density")


FEATURES["obs_density"] = ObsDensityBlock


class LifeRateBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        life_rate = df[COUNTER_COLS].div(df["time_step"].where(df["time_step"] > 0), axis=0)
        return life_rate.add_suffix("_life_rate")


FEATURES["life_rate"] = LifeRateBlock


class LifeRateHistoryBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        history_len = HistoryLenBlock().transform(df)["history_len"]
        history_counters = df[COUNTER_COLS] - df.groupby("vehicle_id")[COUNTER_COLS].transform("first")
        return history_counters.div(history_len.where(history_len > 0), axis=0).add_suffix("_life_rate_history")


FEATURES["life_rate_history"] = LifeRateHistoryBlock


class RateKBlock:
    def rate_k(self, g, k=3):
        dt_k = g["time_step"].diff(k)
        d_k = g[COUNTER_COLS].diff(k)
        return d_k.where(d_k > 0).div(dt_k.where(dt_k > 0), axis=0).add_suffix(f"_rate_{k}")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("vehicle_id")
        return pd.concat([self.rate_k(g, n) for n in [3, 5, 10]], axis=1)


FEATURES["rate_k"] = RateKBlock


class RatioBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        life_rate = LifeRateBlock().transform(df)
        rates_k = RateKBlock().transform(df)
        rates_k.rename(columns=lambda c: c.replace("rate", "ratio"), inplace=True)
        return rates_k.div(np.tile(life_rate.where(life_rate > 0), 3))


FEATURES["ratio"] = RatioBlock


class AccelerationBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("vehicle_id")
        dt = g["time_step"].diff()
        d = g[COUNTER_COLS].diff()
        rate = d.div(dt.where(dt > 0), axis=0)
        rate_prev = rate.groupby(df["vehicle_id"]).shift()
        dt_mid = (dt + dt.groupby(df["vehicle_id"]).shift()).div(2)
        accel = (rate - rate_prev).div(dt_mid.where(dt_mid > 0), axis=0)
        return accel.add_suffix("_accel")


FEATURES["accel"] = AccelerationBlock


class StatisticsBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        k = 10
        rate = CounterRateBlock().transform(df)
        statistics = (rate.groupby(df["vehicle_id"])
                      .expanding()
                      .agg(["mean", "std", "min", "max"]).reset_index(level=0, drop=True))
        statistics.columns = [f"{c}_{s}_{k or "all"}" for c, s in statistics.columns]
        return statistics.reindex(rate.index)

FEATURES["statistics"] = StatisticsBlock


class HistShareBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for prefix in {c.split("_")[0] for c in HIST_COLS}:
            cols = [c for c in HIST_COLS if c.split("_")[0] == prefix]
            total = df[cols].sum(axis=1, skipna=False)
            share = df[cols].div(total.where(total > 0), axis=0)
            parts.append(share)
        percent_hist = pd.concat(parts, axis=1)
        return percent_hist.add_suffix("_share")

FEATURES["hist_share"] = HistShareBlock

class HistDeltaBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("vehicle_id")[HIST_COLS].diff().add_suffix("_delta")

FEATURES["hist_delta"] = HistDeltaBlock

class HistDeltaShareBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        hist_delta = HistDeltaBlock().transform(df)
        hist_delta.rename(columns=lambda c: c.removesuffix("_delta"), inplace=True)
        percent_hist_share = HistShareBlock().transform(hist_delta).add_suffix("_percent")
        return percent_hist_share

FEATURES["hist_delta_share"] = HistDeltaShareBlock

class HistWeightedMeanBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        percent_hist = HistShareBlock().transform(df).rename(columns=lambda c: c.removesuffix("_share"))
        parts = []
        for prefix in {c.split("_")[0] for c in HIST_COLS}:
            cols = [c for c in HIST_COLS if c.split("_")[0] == prefix]
            order = np.arange(1, len(cols) + 1)
            weighted_mean_bin = percent_hist[cols].mul(order, axis=1).sum(axis=1, skipna=False).rename(prefix)
            parts.append(weighted_mean_bin)
        return pd.concat(parts, axis=1).add_suffix("_weighted_mean")

FEATURES["hist_weighted_mean"] = HistWeightedMeanBlock

class HistEntropyBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for prefix in {c.split("_")[0] for c in HIST_COLS}:
            cols = [c for c in HIST_COLS if c.split("_")[0] == prefix]
            parts.append(pd.Series(entropy(df[cols], axis=1), index=df.index, name=prefix))
        entrs = pd.concat(parts, axis=1).add_suffix("_entropy")
        return entrs

FEATURES["hist_entropy"] = HistEntropyBlock

class HistShareUpperBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        percent_hist = HistShareBlock().transform(df).rename(columns=lambda c: c.removesuffix("_share"))
        parts = []
        last_bins = 0.2
        for prefix in {c.split("_")[0] for c in HIST_COLS}:
            cols = [c for c in HIST_COLS if c.split("_")[0] == prefix]
            last_idx = int(len(cols) * last_bins)
            share_upper_bin = percent_hist[cols[-last_idx:]].sum(axis=1, skipna=False).rename(prefix)
            parts.append(share_upper_bin)
        share_upper_bins = pd.concat(parts, axis=1).add_suffix("_share_upper")
        return share_upper_bins

FEATURES["hist_upper_upper"] = HistShareUpperBlock

class HistDistancesBlock:
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        percent_hist = HistShareBlock().transform(df).rename(columns=lambda c: c.removesuffix("_share"))
        parts = []
        g = percent_hist.groupby(df["vehicle_id"])
        for prefix in {c.split("_")[0] for c in HIST_COLS}:
            cols = [c for c in HIST_COLS if c.split("_")[0] == prefix]
            first = g[cols].transform("first")
            shift_l1 = (percent_hist[cols] - first).abs().sum(axis=1, skipna=False).rename(prefix)
            parts.append(shift_l1)
        distances = pd.concat(parts, axis=1).add_suffix("_distance")
        return distances

FEATURES["hist_distance"] = HistDistancesBlock
