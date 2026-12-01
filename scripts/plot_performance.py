
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("../../qlearning_ablation_results.csv")

output_dir = Path("../../performance_plots")
output_dir.mkdir(exist_ok=True)

data = df[df["Test"] == "REWARD_PRESET"].copy()

maps = ["Easy", "Medium", "Hard"]

reward_order = [
    "bad_reward",
    "default",
    "improved_reward"
]

reward_labels = {
    "bad_reward": "Bad Reward",
    "default": "Default",
    "improved_reward": "Improved Reward"
}

colors = {
    "bad_reward": "#E57373",
    "default": "#64A5D8",
    "improved_reward": "#66BB6A"
}

metrics = {
    "Delivered": "Delivery Rate (%)",
    "Steps": "Mean Steps",
    "Total reward": "Mean Total Reward"
}

summary = data.groupby(
    ["Map", "Reward preset"]
).agg(
    delivered_mean=("Delivered", "mean"),
    delivered_sd=("Delivered", "std"),
    steps_mean=("Steps", "mean"),
    steps_sd=("Steps", "std"),
    reward_mean=("Total reward", "mean"),
    reward_sd=("Total reward", "std"),
    n=("Seed", "count")
).reset_index()

summary["delivered_mean"] *= 100
summary["delivered_sd"] *= 100


def plot_metric(mean_col, sd_col, ylabel, title,
                filename, percentage=False):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, map_name in zip(axes, maps):

        subset = summary[summary["Map"] == map_name]

        x = np.arange(len(reward_order))

        means = []
        errors = []

        for reward in reward_order:

            row = subset[
                subset["Reward preset"] == reward
            ]

            if row.empty:
                means.append(np.nan)
                errors.append(0)
                continue

            mean = row[mean_col].iloc[0]
            sd = row[sd_col].iloc[0]
            n = row["n"].iloc[0]

            ci = 2.093 * sd / np.sqrt(n)

            means.append(mean)
            errors.append(ci)

        bars = ax.bar(
            x,
            means,
            yerr=errors,
            capsize=5,
            color=[colors[r] for r in reward_order],
            edgecolor="black",
            linewidth=0.6,
            alpha=0.85
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            ["Bad", "Default", "Improved"],
            rotation=15
        )

        ax.set_title(f"{map_name} Map")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        for bar, value in zip(bars, means):

            if np.isnan(value):
                continue

            ax.annotate(
                f"{value:.1f}",
                (bar.get_x() + bar.get_width()/2,
                 bar.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    plt.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


plot_metric(
    "delivered_mean",
    "delivered_sd",
    "Delivery Rate (%)",
    "Delivery Rate Comparison",
    "delivery_rate.png"
)


plot_metric(
    "steps_mean",
    "steps_sd",
    "Mean Steps",
    "Mean Episode Steps Comparison",
    "mean_steps.png"
)


plot_metric(
    "reward_mean",
    "reward_sd",
    "Mean Total Reward",
    "Mean Total Reward Comparison",
    "mean_total_reward.png"
)


summary.to_csv(
    output_dir / "performance_summary.csv",
    index=False
)

print("\nAll performance plots generated!")
print(summary.to_string(index=False))
