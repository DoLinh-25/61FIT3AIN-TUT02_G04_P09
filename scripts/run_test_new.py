
import sys
import time
import csv
import random
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from environment.gridworld import GridWorld
from starter.student_core import q_learning, select_action


def run_one_experiment(map_name, config, seed):
    env = GridWorld(
        map_name=map_name,
        reward_preset=config["reward_preset"],
    )

    history = {}

    start_time = time.perf_counter()

    q_table = q_learning(
        env,
        episodes=config["episodes"],
        alpha=config["alpha"],
        gamma=config["gamma"],
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=config["epsilon_decay"],
        seed=seed,
        history=history,
    )

    training_time = (time.perf_counter() - start_time) * 1000

    state = env.reset()
    done = False
    steps = 0
    delivered = False
    total_reward = 0

    start_time = time.perf_counter()

    eval_rng = random.Random(seed + 100000)

    while not done:
        action = select_action(
            state,
            q_table,
            env.actions,
            epsilon=0.0,
            rng=eval_rng,
        )

        result = env.step(action)

        state = result.state
        done = result.done
        steps += 1
        total_reward += result.reward

        delivered = (
            delivered
            or bool(result.info.get("delivered", False))
        )

    execution_time = (time.perf_counter() - start_time) * 1000

    return {
        "Map": map_name,
        "Test": config["test"],
        "Changed value": config["value"],
        "Alpha": config["alpha"],
        "Gamma": config["gamma"],
        "Epsilon decay": config["epsilon_decay"],
        "Reward preset": config["reward_preset"],
        "Seed": seed,
        "Training time (ms)": training_time,
        "Execution time (ms)": execution_time,
        "Steps": steps,
        "Delivered": delivered,
        "Total reward": total_reward,
        "Episode returns": history["return"],
        "Q-table size": len(q_table),
    }


def main():

    EPISODES = 5000
    REPETITIONS = 20

    maps = ["Easy", "Medium", "Hard"]

    ALPHA_VALUES = [0.05, 0.2, 0.5]
    GAMMA_VALUES = [0.5, 0.7, 0.8, 0.99]
    EPSILON_DECAY_VALUES = [0.9, 0.95, 0.99, 0.999]

    REWARD_PRESETS = [
        "bad_reward",
        "default",
        "improved_reward",
    ]

    BASELINE = {
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon_decay": 0.995,
        "reward_preset": "default",
    }

    experiments = []

    for alpha in ALPHA_VALUES:

        for reward in REWARD_PRESETS:

            config = BASELINE.copy()

            config["alpha"] = alpha
            config["reward_preset"] = reward

            config["test"] = "ALPHA_REWARD"
            config["value"] = f"Alpha={alpha}, Reward={reward}"
            config["episodes"] = EPISODES

            experiments.append(config)

    for gamma in GAMMA_VALUES:

        for reward in REWARD_PRESETS:

            config = BASELINE.copy()

            config["gamma"] = gamma
            config["reward_preset"] = reward

            config["test"] = "GAMMA_REWARD"
            config["value"] = f"Gamma={gamma}, Reward={reward}"
            config["episodes"] = EPISODES

            experiments.append(config)


    for epsilon_decay in EPSILON_DECAY_VALUES:

        for reward in REWARD_PRESETS:

            config = BASELINE.copy()

            config["epsilon_decay"] = epsilon_decay
            config["reward_preset"] = reward

            config["test"] = "EPSILON_REWARD"
            config["value"] = (
                f"Epsilon decay={epsilon_decay}, Reward={reward}"
            )
            config["episodes"] = EPISODES

            experiments.append(config)

    results = []

    total_experiments = (
        len(maps) * len(experiments) * REPETITIONS
    )

    current = 0

    print("\n========== TWO-FACTOR HYPERPARAMETER EXPERIMENT ==========")
    print(f"Total configurations: {len(experiments)}")
    print(f"Maps: {len(maps)}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Total runs: {total_experiments}")
    print("=========================================================\n")

    for map_name in maps:

        for config in experiments:

            for run_number in range(REPETITIONS):

                current += 1

                seed = 42 + run_number

                result = run_one_experiment(
                    map_name,
                    config,
                    seed,
                )

                results.append(result)

                print(
                    f"[{current}/{total_experiments}] "
                    f"Map={map_name} | "
                    f"Test={config['test']} | "
                    f"{config['value']} | "
                    f"Run={run_number + 1}/{REPETITIONS} | "
                    f"Delivered={result['Delivered']} | "
                    f"Steps={result['Steps']}"
                )

    episode_returns_file = (
        project_root / "qlearning_episode_returns.csv"
    )

    with open(
        episode_returns_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        fieldnames = [
            "Map",
            "Test",
            "Changed value",
            "Alpha",
            "Gamma",
            "Epsilon decay",
            "Reward preset",
            "Seed",
            "Episode",
            "Return",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:

            for episode, episode_return in enumerate(
                row["Episode returns"], start=1
            ):

                writer.writerow({
                    "Map": row["Map"],
                    "Test": row["Test"],
                    "Changed value": row["Changed value"],
                    "Alpha": row["Alpha"],
                    "Gamma": row["Gamma"],
                    "Epsilon decay": row["Epsilon decay"],
                    "Reward preset": row["Reward preset"],
                    "Seed": row["Seed"],
                    "Episode": episode,
                    "Return": episode_return,
                })

    print(f"\nEpisodic returns saved to: {episode_returns_file}")

    output_file = project_root / "qlearning_ablation_results.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)


    print("\n========== EXPERIMENT SUMMARY ==========")

    for map_name in maps:

        for config in experiments:

            group = [
                row for row in results
                if row["Map"] == map_name
                and row["Test"] == config["test"]
                and row["Changed value"] == config["value"]
            ]

            success_rate = (
                sum(row["Delivered"] for row in group)
                / len(group) * 100
            )

            average_steps = (
                sum(row["Steps"] for row in group)
                / len(group)
            )

            average_reward = (
                sum(row["Total reward"] for row in group)
                / len(group)
            )

            print(
                f"\nMap={map_name} | "
                f"Test={config['test']} | "
                f"{config['value']}"
            )

            print(f"Success rate: {success_rate:.1f}%")
            print(f"Average steps: {average_steps:.2f}")
            print(f"Average reward: {average_reward:.2f}")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
