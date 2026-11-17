import pandas as pd
from scipy.stats import spearmanr

PAIRS = [
    (25, 28),
]


def load_active_power(path="data/PowerMeasurement2025.csv"): # Check and ensure correct path
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["active_power"] = df["consumed_kW"] - df["generated_kW"]
    return df.pivot_table(
        index="timestamp",
        columns="gridElementId",
        values="active_power",
        aggfunc="mean",
    )


def main():
    power = load_active_power()

    for node_a, node_b in PAIRS:
        pair = power[[node_a, node_b]].dropna()
        rho = spearmanr(pair[node_a], pair[node_b])[0]
        print(f"Spearman rho ({node_a} vs {node_b}): {rho:.4f}")


if __name__ == "__main__":
    main()