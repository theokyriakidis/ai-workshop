import numpy as np
import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def summarize_by_group(df):
    summary = df.groupby("group")["measurement"].agg(["mean", "std", "count"])
    return summary


def fit_trend(df):
    x = df["tempurature_c"].to_numpy()
    y = df["measurement"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


def main():
    df = load_data("sample_data.csv")

    print("Loaded", len(df), "rows")
    print()

    print("Summary by group:")
    print(summarize_by_group(df))
    print()

    slope, intercept = fit_trend(df)
    print(f"Fitted trend: measurement = {slope:.2f} * temperature_c + {intercept:.2f}")


if __name__ == "__main__":
    main()
