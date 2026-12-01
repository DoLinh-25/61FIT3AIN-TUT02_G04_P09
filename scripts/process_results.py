import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import t

INPUT_FILE = "../../qlearning_episode_returns.csv"
OUTPUT_FILE = "../data/qlearning_returns_with_ci.csv"

CHUNK_SIZE = 100_000
EPISODES_PER_BIN = 50

config_cols = [
    "Map",
    "Test",
    "Changed value",
    "Alpha",
    "Gamma",
    "Epsilon decay",
    "Reward preset"
]

seed_cols = config_cols + ["Seed", "Episode group"]

partial_results = []

print("Reading original CSV...")

for chunk in pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE):

    chunk["Episode group"] = (
        (chunk["Episode"] - 1) // EPISODES_PER_BIN
    ) * EPISODES_PER_BIN + 1

    grouped = chunk.groupby(seed_cols)["Return"].agg(
        ["sum", "count"]
    ).reset_index()

    partial_results.append(grouped)

    print("Processed chunk:", len(partial_results))


print("Combining results...")

all_results = pd.concat(
    partial_results,
    ignore_index=True
)

seed_results = all_results.groupby(seed_cols).agg(
    total_return=("sum", "sum"),
    total_episodes=("count", "sum")
).reset_index()

seed_results["Seed Mean Return"] = (
    seed_results["total_return"] /
    seed_results["total_episodes"]
)


print("Calculating confidence intervals...")

summary_cols = config_cols + ["Episode group"]

summary = seed_results.groupby(summary_cols)[
    "Seed Mean Return"
].agg(
    Mean="mean",
    SD="std",
    N="count"
).reset_index()

summary["SE"] = summary["SD"] / np.sqrt(summary["N"])

summary["t_critical"] = summary["N"].apply(
    lambda n: t.ppf(0.975, n - 1) if n > 1 else np.nan
)

summary["CI_lower"] = (
    summary["Mean"] -
    summary["t_critical"] * summary["SE"]
)

summary["CI_upper"] = (
    summary["Mean"] +
    summary["t_critical"] * summary["SE"]
)


summary.to_csv(OUTPUT_FILE, index=False)

print("\nCompleted!")
print("Output:", OUTPUT_FILE)
print("Rows:", len(summary))
print("Columns:", list(summary.columns))
