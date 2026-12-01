import pandas as pd
import numpy as np
from scipy.stats import t

INPUT_FILE = "../../qlearning_episode_returns.csv"

CHUNK_SIZE = 100_000
EPISODES_PER_BIN = 50
FINAL_EPISODES = 500
TOLERANCE = 0.10

OUTPUT_RETURN = "qlearning_returns_with_ci.csv"
OUTPUT_SEED = "convergence_per_seed.csv"
OUTPUT_CONVERGENCE = "convergence_summary.csv"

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

print("Reading original CSV...")

partial_results = []

for i, chunk in enumerate(
    pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE)
):

    chunk["Episode group"] = (
        ((chunk["Episode"] - 1) // EPISODES_PER_BIN)
        * EPISODES_PER_BIN + 1
    )

    grouped = chunk.groupby(seed_cols)["Return"].agg(
        total_return="sum",
        total_episodes="count"
    ).reset_index()

    partial_results.append(grouped)

    print(f"Processed chunk {i + 1}")

print("\nCombining data...")

all_results = pd.concat(
    partial_results,
    ignore_index=True
)

seed_results = all_results.groupby(seed_cols).agg(
    total_return=("total_return", "sum"),
    total_episodes=("total_episodes", "sum")
).reset_index()

seed_results["Seed Mean Return"] = (
    seed_results["total_return"]
    / seed_results["total_episodes"]
)

print("\nCalculating episodic return statistics...")

summary_cols = config_cols + ["Episode group"]

return_summary = seed_results.groupby(summary_cols)[
    "Seed Mean Return"
].agg(
    Mean="mean",
    SD="std",
    N="count"
).reset_index()

return_summary["SE"] = (
    return_summary["SD"] / np.sqrt(return_summary["N"])
)

return_summary["t_critical"] = return_summary["N"].apply(
    lambda n: t.ppf(0.975, n - 1) if n > 1 else np.nan
)

return_summary["CI_lower"] = (
    return_summary["Mean"]
    - return_summary["t_critical"] * return_summary["SE"]
)

return_summary["CI_upper"] = (
    return_summary["Mean"]
    + return_summary["t_critical"] * return_summary["SE"]
)

return_summary.to_csv(OUTPUT_RETURN, index=False)

print("\nCalculating convergence per seed...")

convergence_results = []

group_cols = config_cols + ["Seed"]

for keys, group in seed_results.groupby(group_cols):

    group = group.sort_values("Episode group")

    values = group["Seed Mean Return"].to_numpy()
    episodes = group["Episode group"].to_numpy()

    if len(values) < FINAL_EPISODES // EPISODES_PER_BIN:
        convergence_episode = np.nan

    else:
        final_bins = FINAL_EPISODES // EPISODES_PER_BIN

        final_mean = np.mean(values[-final_bins:])

        threshold = abs(final_mean) * TOLERANCE

        convergence_episode = np.nan

        if threshold > 0:
            for i in range(len(values)):

                deviations = np.abs(values[i:] - final_mean)

                if np.all(deviations <= threshold):
                    convergence_episode = int(episodes[i])
                    break

    result = dict(zip(group_cols, keys))

    result["Convergence episode"] = convergence_episode

    result["Converged"] = (
        not np.isnan(convergence_episode)
    )

    convergence_results.append(result)

convergence_df = pd.DataFrame(convergence_results)

convergence_df.to_csv(OUTPUT_SEED, index=False)

print("\nCalculating convergence confidence intervals...")

convergence_summary = convergence_df.groupby(config_cols).agg(
    Total_seeds=("Seed", "count"),
    Converged_seeds=("Converged", "sum"),
    Mean_convergence=("Convergence episode", "mean"),
    SD=("Convergence episode", "std")
).reset_index()

convergence_summary["SE"] = (
    convergence_summary["SD"]
    / np.sqrt(convergence_summary["Converged_seeds"])
)

convergence_summary["t_critical"] = (
    convergence_summary["Converged_seeds"].apply(
        lambda n: t.ppf(0.975, n - 1) if n > 1 else np.nan
    )
)

convergence_summary["CI_lower"] = (
    convergence_summary["Mean_convergence"]
    - convergence_summary["t_critical"]
    * convergence_summary["SE"]
)

convergence_summary["CI_upper"] = (
    convergence_summary["Mean_convergence"]
    + convergence_summary["t_critical"]
    * convergence_summary["SE"]
)

convergence_summary.to_csv(
    OUTPUT_CONVERGENCE,
    index=False
)


print("\n======================================")
print("ANALYSIS COMPLETED!")
print("======================================")

print("Return statistics:", OUTPUT_RETURN)
print("Convergence per seed:", OUTPUT_SEED)
print("Convergence summary:", OUTPUT_CONVERGENCE)

print("\nTotal seed records:", len(convergence_df))

print(
    "Converged seeds:",
    convergence_df["Converged"].sum()
)

print(
    "Non-converged seeds:",
    (~convergence_df["Converged"]).sum()
)

print("\nConvergence summary preview:")
print(convergence_summary.head(10))