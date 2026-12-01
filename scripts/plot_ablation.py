
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATA_FILE = Path("../data/qlearning_returns_with_ci.csv")
OUTPUT_DIR = Path("../../ablation_plots")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)

maps = ["Easy", "Medium", "Hard"]


def plot_learning_curves(
    data,
    test_name,
    parameter_name,
    output_name
):

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 5),
        sharey=False
    )

    for ax, map_name in zip(axes, maps):

        map_data = data[
            (data["Map"] == map_name) &
            (data["Test"] == test_name)
        ]

        combinations = map_data[
            ["Changed value", "Reward preset"]
        ].drop_duplicates()

        for _, combination in combinations.iterrows():

            changed_value = combination["Changed value"]
            reward = combination["Reward preset"]

            subset = map_data[
                (map_data["Changed value"] == changed_value) &
                (map_data["Reward preset"] == reward)
            ].sort_values("Episode group")

            label = f"{changed_value}, {reward}"

            x = subset["Episode group"]
            mean = subset["Mean"]
            lower = subset["CI_lower"]
            upper = subset["CI_upper"]

            line, = ax.plot(
                x,
                mean,
                linewidth=1.5,
                label=label
            )

            ax.fill_between(
                x,
                lower,
                upper,
                color=line.get_color(),
                alpha=0.12
            )

        ax.set_title(f"{map_name} Map")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean Episodic Return")
        ax.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        fontsize=7
    )

    fig.suptitle(
        f"{parameter_name} Ablation - Learning Curves",
        fontsize=14
    )

    fig.tight_layout(rect=[0, 0.12, 1, 0.93])

    output_path = OUTPUT_DIR / output_name

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")

plot_learning_curves(
    df,
    "ALPHA_REWARD",
    "Alpha",
    "alpha_ablation.png"
)

plot_learning_curves(
    df,
    "GAMMA_REWARD",
    "Gamma",
    "gamma_ablation.png"
)

plot_learning_curves(
    df,
    "EPSILON_REWARD",
    "Epsilon Decay",
    "epsilon_ablation.png"
)


print("\nAll plots generated successfully.")
