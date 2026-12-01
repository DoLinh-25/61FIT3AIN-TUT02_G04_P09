from __future__ import annotations

import random
from typing import Callable, Dict, Iterable, Optional, Tuple

State = Tuple[int, int, bool]
QTable = Dict[Tuple[State, str], float]


def select_action(
    state,
    q_table,
    actions,
    epsilon,
    rng=None,
):

    import random

    rng = rng if rng is not None else random
    action_list = list(actions)

    if not action_list:
        raise ValueError("Actions must be non-empty.")

    if rng.random() < epsilon:
        return rng.choice(action_list)

    q_values = [
        q_table.get((state, action), 0.0)
        for action in action_list
    ]

    best_value = max(q_values)

    best_actions = [
        action
        for action, value in zip(action_list, q_values)
        if value == best_value
    ]

    return best_actions[0]


def q_learning(
    env,
    episodes: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    *,
    epsilon_min=None,
    epsilon_decay: float = 0.995,
    seed=None,
    history=None,
    callback=None,
):

    import random

    rng = random.Random(seed)
    actions = tuple(env.actions)

    if not actions:
        raise ValueError("Actions must be non-empty.")

    if episodes <= 0:
        raise ValueError("Episodes must be positive.")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1.")

    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1.")

    if not 0 <= epsilon_decay <= 1:
        raise ValueError("epsilon_decay must be between 0 and 1.")

    eps = float(epsilon)
    eps_floor = 0.05 if epsilon_min is None else float(epsilon_min)

    if not 0 <= eps_floor <= eps:
        raise ValueError("epsilon_min must be between 0 and initial epsilon.")

    if not 0 <= eps_floor <= 1:
        raise ValueError("epsilon_min must be between 0 and 1.")

    q_table = {}

    for episode in range(episodes):
        state = env.reset()

        done = False
        episode_return = 0.0
        episode_steps = 0

        delivered = False
        hit_danger = False
        picked_up = False

        while not done:
            action = select_action(
                state,
                q_table,
                actions,
                eps,
                rng,
            )

            result = env.step(action)

            next_state = result.state
            reward = result.reward
            done = result.done

            old_q = q_table.get((state, action), 0.0)

            true_terminal = (
                    result.info.get("delivered", False)
                    or (
                            result.info.get("hit_danger", False)
                            and env.danger_terminates_episode
                    )
            )

            if true_terminal:
                target = reward
            else:
                best_next_q = max(
                    q_table.get((next_state, next_action), 0.0)
                    for next_action in actions
                )
                target = reward + gamma * best_next_q

            q_table[(state, action)] = old_q + alpha * (
                target - old_q
            )

            state = next_state

            episode_return += reward
            episode_steps += 1

            delivered = delivered or bool(
                result.info.get("delivered", False)
            )
            hit_danger = hit_danger or bool(
                result.info.get("hit_danger", False)
            )
            picked_up = picked_up or bool(
                result.info.get("picked_up", False)
            )


        if history is not None:
            history.setdefault("return", []).append(episode_return)
            history.setdefault("steps", []).append(episode_steps)
            history.setdefault("delivered", []).append(delivered)
            history.setdefault("danger", []).append(hit_danger)
            history.setdefault("picked_up", []).append(picked_up)
            history.setdefault("epsilon", []).append(eps)

        if callback is not None:
            callback(episode, q_table)

        eps = max(eps_floor, eps * epsilon_decay)

    return q_table