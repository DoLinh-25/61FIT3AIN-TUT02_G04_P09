from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.gridworld import (  # noqa: E402
    CELL_DANGER, CELL_GOAL, CELL_PICKUP, CELL_START, CELL_WALL,
    GridWorld, list_maps, list_reward_presets,
)
from starter.student_core import q_learning, select_action  # noqa: E402

SCENARIO_FILE = ROOT / "data" / "scenarios.json"
ACTION_ARROWS = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}
ACTION_VECTORS = {"UP": (-0.27, 0), "DOWN": (0.27, 0), "LEFT": (0, -0.27), "RIGHT": (0, 0.27)}
CELL_COLORS = {
    CELL_START: "#bfdbfe", "EMPTY": "#ffffff", CELL_WALL: "#334155",
    CELL_PICKUP: "#fde68a", CELL_GOAL: "#86efac", CELL_DANGER: "#fca5a5",
}
CELL_LABELS = {CELL_START: "S", "EMPTY": "", CELL_WALL: "", CELL_PICKUP: "P", CELL_GOAL: "G", CELL_DANGER: "D"}

st.set_page_config(page_title="Campus Delivery Agent", page_icon="🤖", layout="wide")
st.title("🤖 Autonomous Campus Delivery Agent")
st.caption("Tabular Q-learning · GridWorld simulation · Policy inspection · Benchmark evaluation")


def load_scenarios():
    if not SCENARIO_FILE.exists():
        return []
    with SCENARIO_FILE.open("r", encoding="utf-8") as f:
        return json.load(f).get("scenarios", [])


def make_env(map_name: str, reward_preset: str) -> GridWorld:
    return GridWorld(map_name=map_name, reward_preset=reward_preset)


def greedy_action(state, q_table, actions, seed=0):
    """Greedy action with deterministic tie-breaking in environment action order."""
    values = [q_table.get((state, a), 0.0) for a in actions]
    best = max(values)
    return next(a for a, value in zip(actions, values) if value == best)


def draw_grid(env, ax=None, agent=True, title=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, env.width * 0.65), max(4, env.height * 0.65)))
    else:
        fig = ax.figure
    ax.clear()
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for r in range(env.height):
        for c in range(env.width):
            kind = env.cell_type(r, c)
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=CELL_COLORS.get(kind, "white"), edgecolor="#cbd5e1", linewidth=0.8))
            label = CELL_LABELS.get(kind, "")
            if label:
                ax.text(c + .5, r + .5, label, ha="center", va="center", fontsize=10, color="#1e293b", weight="bold")
    if agent:
        r, c = env.position
        ax.text(c + .5, r + .5, "🤖", ha="center", va="center", fontsize=13)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def q_heatmap(env, q_table, has_package: bool):
    values = np.full((env.height, env.width), np.nan, dtype=float)
    for r in range(env.height):
        for c in range(env.width):
            if env.cell_type(r, c) == CELL_WALL:
                continue
            state = (r, c, has_package)
            values[r, c] = max(q_table.get((state, a), 0.0) for a in env.actions)
    fig, ax = plt.subplots(figsize=(max(6, env.width * .7), max(4, env.height * .7)))
    masked = np.ma.masked_invalid(values)
    image = ax.imshow(masked, cmap="viridis", interpolation="none")
    for r in range(env.height):
        for c in range(env.width):
            kind = env.cell_type(r, c)
            if kind == CELL_WALL:
                ax.add_patch(Rectangle((c-.5, r-.5), 1, 1, color="#334155"))
            else:
                ax.text(c, r, f"{values[r,c]:.1f}", ha="center", va="center", fontsize=7, color="white" if np.isfinite(values[r,c]) else "black")
                label = CELL_LABELS.get(kind, "")
                if label:
                    ax.text(c, r-.28, label, ha="center", va="center", fontsize=7, color="black", weight="bold")
    ax.set_title(f"Maximum Q-value heatmap — has_package={has_package}")
    ax.set_xticks(range(env.width)); ax.set_yticks(range(env.height))
    fig.colorbar(image, ax=ax, fraction=.035, pad=.04, label="max Q(s, a)")
    fig.tight_layout()
    return fig


def policy_plot(env, q_table, has_package: bool):
    fig, ax = draw_grid(env, agent=False, title=f"Greedy policy — has_package={has_package}")
    for r in range(env.height):
        for c in range(env.width):
            if env.cell_type(r, c) in (CELL_WALL, CELL_START, CELL_PICKUP, CELL_GOAL, CELL_DANGER):
                continue
            state = (r, c, has_package)
            action = greedy_action(state, q_table, env.actions)
            ax.text(c + .5, r + .5, ACTION_ARROWS[action], ha="center", va="center", fontsize=16, color="#7c3aed", weight="bold")
    fig.tight_layout()
    return fig


def run_episode(map_name, preset, policy, q_table=None, seed=0):
    env = make_env(map_name, preset)
    rng = random.Random(seed)
    frames = []
    total_reward = 0.0
    delivered = danger = picked = timed_out = False
    done = False
    frames.append({"grid": env.render_ascii(), "state": env.state, "step": 0, "reward": 0.0, "info": "start"})
    while not done:
        if policy == "random":
            action = rng.choice(env.actions)
        else:
            action = select_action(env.state, q_table, env.actions, epsilon=0.0, rng=rng)
        result = env.step(action)
        total_reward += result.reward
        delivered = delivered or bool(result.info.get("delivered"))
        danger = danger or bool(result.info.get("hit_danger"))
        picked = picked or bool(result.info.get("picked_up"))
        timed_out = timed_out or bool(result.info.get("timed_out"))
        frames.append({"grid": env.render_ascii(), "state": result.state, "step": env.steps_taken, "reward": total_reward, "info": action})
        done = result.done
    return {"frames": frames, "steps": env.steps_taken, "return": total_reward, "delivered": delivered, "danger": danger, "picked": picked, "timed_out": timed_out}


def train_agent(map_name, preset, episodes, alpha, gamma, epsilon, decay, seed):
    env = make_env(map_name, preset)
    history = {}
    started = time.perf_counter()
    q_table = q_learning(env, episodes=episodes, alpha=alpha, gamma=gamma, epsilon=epsilon,
                         epsilon_decay=decay, epsilon_min=0.05, seed=seed, history=history)
    elapsed = time.perf_counter() - started
    return q_table, history, elapsed


with st.sidebar:
    st.header("1. Environment")
    maps = list_maps()
    map_name = st.selectbox("Select map", maps, index=maps.index("easy") if "easy" in maps else 0)
    presets = list_reward_presets()
    reward_preset = st.selectbox("Reward preset", presets, index=presets.index("default") if "default" in presets else 0)
    st.divider()
    st.header("2. Q-learning parameters")
    episodes = st.slider("Training episodes", 100, 5000, 2000, 100)
    alpha = st.slider("α — Learning rate", 0.01, 1.0, 0.1, 0.01)
    gamma = st.slider("γ — Discount factor", 0.0, 1.0, 0.9, 0.01)
    epsilon = st.slider("ε — Initial exploration rate", 0.0, 1.0, 1.0, 0.05)
    epsilon_decay = st.slider("ε decay per episode", 0.90, 0.999, 0.995, 0.001, format="%.3f")
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    train_clicked = st.button("🚀 Train Q-learning agent", type="primary", use_container_width=True)

if train_clicked:
    with st.spinner("Training the Q-learning agent..."):
        q_table, history, elapsed = train_agent(map_name, reward_preset, episodes, alpha, gamma, epsilon, epsilon_decay, int(seed))
    st.session_state["q_table"] = q_table
    st.session_state["history"] = history
    st.session_state["trained_config"] = {"map": map_name, "preset": reward_preset, "alpha": alpha, "gamma": gamma, "epsilon": epsilon, "decay": epsilon_decay, "episodes": episodes, "seed": int(seed)}
    st.session_state["training_time"] = elapsed
    st.session_state.pop("comparison", None)

q_table = st.session_state.get("q_table")
history = st.session_state.get("history")
trained_config = st.session_state.get("trained_config")
env = make_env(map_name, reward_preset)

if q_table is not None and trained_config and (trained_config["map"] != map_name or trained_config["preset"] != reward_preset):
    st.warning("The selected map or reward preset differs from the trained configuration. Retrain the agent before inspecting its policy.")
    q_table = None

st.subheader("Environment overview")
left, right = st.columns([1.35, 1])
with left:
    fig, _ = draw_grid(env, title=f"{map_name.title()} map ({env.height} × {env.width})")
    st.pyplot(fig, clear_figure=True)
with right:
    st.markdown("**Legend**")
    st.markdown("🟦 Start · 🟨 Pickup · 🟩 Goal · 🟥 Danger · ⬛ Wall · 🤖 Agent")
    st.metric("Maximum steps per episode", env.max_steps)
    st.metric("Available actions", len(env.actions))
    st.metric("Reward preset", reward_preset)

if q_table is None:
    st.info("Choose the environment and hyperparameters in the sidebar, then click **Train Q-learning agent**.")
else:
    st.success(f"Agent trained: {len(q_table):,} Q-table entries · {st.session_state['training_time']:.2f} seconds")
    st.caption(f"Trained configuration: {trained_config}")
    tabs = st.tabs(["Training telemetry", "Q-value heatmaps", "Policy arrows", "Live comparison", "Benchmark scenarios"])

    with tabs[0]:
        st.subheader("Episodic reward")
        returns = pd.DataFrame({"Episode": range(1, len(history.get("return", [])) + 1), "Reward": history.get("return", [])}).set_index("Episode")
        st.line_chart(returns)
        window = min(100, max(1, len(returns)))
        if len(returns):
            smooth = returns["Reward"].rolling(window=window, min_periods=1).mean()
            st.line_chart(pd.DataFrame({f"Moving average ({window} episodes)": smooth}))
        metric_cols = st.columns(4)
        metric_cols[0].metric("Mean return", f"{np.mean(history['return']):.2f}")
        metric_cols[1].metric("Delivery rate", f"{np.mean(history['delivered'])*100:.1f}%")
        metric_cols[2].metric("Danger rate", f"{np.mean(history['danger'])*100:.1f}%")
        metric_cols[3].metric("Mean episode steps", f"{np.mean(history['steps']):.1f}")

    with tabs[1]:
        has_package = st.radio("Package status", [False, True], format_func=lambda x: "Carrying package" if x else "Package not collected", horizontal=True, key="heat_status")
        st.pyplot(q_heatmap(env, q_table, has_package), clear_figure=True)
        st.caption(
            "Each cell shows maxₐ Q(s,a). Walls are masked. "
            "Unvisited state-action values default to 0.0."
        )

    with tabs[2]:
        has_package_policy = st.radio("Policy state", [False, True], format_func=lambda x: "Before pickup" if not x else "After pickup", horizontal=True, key="policy_status")
        st.pyplot(policy_plot(env, q_table, has_package_policy), clear_figure=True)
        st.caption(
            "Arrows indicate the greedy action selected from the learned Q-table. "
            "Unvisited state-action values default to zero, so arrows in unvisited "
            "states may reflect tie-breaking rather than learned preferences."
        )
    with tabs[3]:
        st.subheader("Trained agent vs random baseline")
        st.write("Both agents start from the same map and reward preset. Playback is generated using the same deterministic environment dynamics.")
        if st.button("▶ Run live comparison", type="primary"):
            trained_run = run_episode(map_name, reward_preset, "trained", q_table, int(seed) + 100)
            random_run = run_episode(map_name, reward_preset, "random", seed=int(seed) + 200)
            max_frames = max(len(trained_run["frames"]), len(random_run["frames"]))
            trained_slot, random_slot = st.columns(2)
            trained_view, random_view = trained_slot.empty(), random_slot.empty()
            trained_caption, random_caption = trained_slot.empty(), random_slot.empty()
            status = st.empty()
            for frame_index in range(max_frames):
                for view, caption, run, label in [(trained_view, trained_caption, trained_run, "Trained Q-learning agent"), (random_view, random_caption, random_run, "Random baseline")]:
                    frame = run["frames"][min(frame_index, len(run["frames"])-1)]
                    frame_env = make_env(map_name, reward_preset)
                    # Reconstruct displayed state without mutating the real evaluation run.
                    frame_env.reset()
                    rr, cc, carrying = frame["state"]
                    frame_env._pos = (rr, cc)
                    frame_env._has_package = carrying
                    fig, _ = draw_grid(frame_env, title=f"{label} — step {frame['step']}")
                    view.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                    caption.caption(f"Action: {frame['info']} · Cumulative reward: {frame['reward']:.1f} · Package: {carrying}")
                status.info(f"Playback frame {frame_index + 1}/{max_frames}")
                time.sleep(0.25)
            st.markdown("**Comparison summary**")
            c1, c2 = st.columns(2)
            c1.write({k: trained_run[k] for k in ["steps", "return", "delivered", "danger", "picked", "timed_out"]})
            c2.write({k: random_run[k] for k in ["steps", "return", "delivered", "danger", "picked", "timed_out"]})

    with tabs[4]:
        st.subheader("Benchmark scenarios from data/scenarios.json")
        scenarios = load_scenarios()
        if not scenarios:
            st.error("No scenarios were found in data/scenarios.json")
        else:
            scenario_df = pd.DataFrame([{ "ID": s["id"], "Class": s.get("class", ""), "Map": s["map"], "Reward preset": s["reward_preset"], "Description": s.get("description", "") } for s in scenarios])
            st.dataframe(scenario_df, use_container_width=True, hide_index=True)
            eval_episodes = st.number_input("Evaluation episodes per scenario", min_value=1, max_value=30, value=20, step=1)

            if st.button("Run all benchmark scenarios"):
                rows = []
                progress = st.progress(0)

                for index, scenario in enumerate(scenarios):
                    s_map = scenario["map"]
                    s_preset = scenario["reward_preset"]

                    s_q, _, _ = train_agent(
                        s_map,
                        s_preset,
                        episodes,
                        alpha,
                        gamma,
                        epsilon,
                        epsilon_decay,
                        int(seed) + index
                    )

                    trained_outcomes = []
                    random_outcomes = []

                    for rep in range(int(eval_episodes)):
                        episode_seed = int(seed) + 1000 + index * 100 + rep

                        trained_outcome = run_episode(
                            s_map,
                            s_preset,
                            "trained",
                            s_q,
                            episode_seed
                        )
                        trained_outcomes.append(trained_outcome)

                        random_outcome = run_episode(
                            s_map,
                            s_preset,
                            "random",
                            None,
                            episode_seed
                        )
                        random_outcomes.append(random_outcome)

                    rows.append({
                        "Scenario": scenario["id"],
                        "Policy": "Trained",
                        "Map": s_map,
                        "Reward": s_preset,
                        "Delivery rate (%)": 100 * np.mean(
                            [x["delivered"] for x in trained_outcomes]
                        ),
                        "Pickup rate (%)": 100 * np.mean(
                            [x["picked"] for x in trained_outcomes]
                        ),
                        "Mean steps": np.mean(
                            [x["steps"] for x in trained_outcomes]
                        ),
                        "Mean return": np.mean(
                            [x["return"] for x in trained_outcomes]
                        ),
                        "Danger rate (%)": 100 * np.mean(
                            [x["danger"] for x in trained_outcomes]
                        ),
                    })

                    rows.append({
                        "Scenario": scenario["id"],
                        "Policy": "Random",
                        "Map": s_map,
                        "Reward": s_preset,
                        "Delivery rate (%)": 100 * np.mean(
                            [x["delivered"] for x in random_outcomes]
                        ),
                        "Mean steps": np.mean(
                            [x["steps"] for x in random_outcomes]
                        ),
                        "Mean return": np.mean(
                            [x["return"] for x in random_outcomes]
                        ),
                        "Danger rate (%)": 100 * np.mean(
                            [x["danger"] for x in random_outcomes]
                        ),
                        "Pickup rate (%)": 100 * np.mean(
                            [x["picked"] for x in random_outcomes]
                        ),
                    })

                    progress.progress((index + 1) / len(scenarios))

                result_df = pd.DataFrame(rows)
                st.session_state["benchmark_results"] = result_df

            if "benchmark_results" in st.session_state:
                st.dataframe(
                    st.session_state["benchmark_results"],
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download benchmark CSV",
                    st.session_state["benchmark_results"].to_csv(index=False).encode("utf-8"),
                    "benchmark_results.csv",
                    "text/csv"
                )
st.divider()
st.caption("The application trains a tabular Q-learning agent locally. Results depend on the selected map, reward preset, hyperparameters, and random seed.")
