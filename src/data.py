import datetime
import pathlib

import pandas as pd
import requests
from tqdm import tqdm

from src.config import PROJECT_DIR, DATA_DIR, DATA_FILES, REPORTS_DIR


def download_data():
    """
    Download data from researchdata.se
    """

    print("Base data directory: ", pathlib.Path(PROJECT_DIR, DATA_DIR))

    files = [file for split in DATA_FILES.values() for file in split]

    # files = ["train_operational_readouts.csv", "train_specifications.csv", "train_tte.csv",
    #          "validation_operational_readouts.csv", "validation_specifications.csv", "validation_labels.csv",
    #          "test_operational_readouts.csv", "test_specifications.csv", "test_labels.csv"]

    print("Next files will be downloaded: ", files)

    print("Loading data...")
    print("-" * 80)
    for file in files:
        print("Loading file: ", file)

        path = pathlib.Path(DATA_DIR, file)
        if not path.exists():
            response = requests.get(f"https://api.researchdata.se/dataset/2024-34/3/file/data/{path.name}", stream=True)

            if response.status_code == 200:
                total_size = int(response.headers.get("content-length", 0))
                print(f"Total size: {round(total_size / 1024 / 1024, 2)} MB")
                block_size = 1024

                with tqdm(total=total_size, unit="B", unit_scale=True, desc=file) as pbar:
                    with open(path, "wb") as f:
                        for data in response.iter_content(chunk_size=block_size):
                            if data:
                                f.write(data)
                                pbar.update(len(data))
                        print("File saved: ", path.name)

            else:
                print("Response code: ", response.status_code)
        else:
            print("File exists: ", path.name)
        print("-" * 80)

    print("Done!")


def load_split(split):
    if split not in ["train", "validation", "test"]:
        raise ValueError("Split must be one of \"train\", \"validation\" or \"test\"")

    data_frames = []

    for file in DATA_FILES[split]:
        df = pd.read_csv(pathlib.Path(DATA_DIR, file))
        if "vehicle_id" in df.columns and "time_step" in df.columns:
            df.sort_values(["vehicle_id", "time_step"], inplace=True)
        data_frames.append(df)

    return data_frames


def load_flattened_data(split):
    df_opr, df_spec, df_labels = load_split(split)
    df = pd.merge(df_opr, df_spec, how="left", on="vehicle_id")
    df = pd.merge(df, df_labels, how="left", on="vehicle_id")
    return df


def save_dataframe(df: pd.DataFrame):
    date = datetime.datetime.today().strftime("%Y-%m-%d %H:%M:%S")
    path = pathlib.Path(REPORTS_DIR, f"report-{date}").with_suffix(".csv")
    df.to_csv(path, index=False)
    print("Data saved: ", path.name)


if __name__ == "__main__":
    download_data()
