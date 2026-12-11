"""
Multi-seed evaluation of the trained PPO agent at Silverstone vs simple scripted
strategies, all run in the SAME environment (F1StrategyEnv) over many seeds.

experiments/run_inference.py plays a single episode (seed 42); this script reports
expectations over many seeds, which is what E[Position] / E[Points] should mean.

Usage:
    python -m experiments.evaluate_ppo            # 300 seeds
    python -m experiments.evaluate_ppo --seeds 1000
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import collections
import numpy as np
from stable_baselines3 import PPO

from src.rl.environment import F1StrategyEnv
from src.simulation.race_engine import TrackConfig
from src.core.tyre_model import TyreCompoundParams

COMPOUND_PARAMS = {
    "soft":   TyreCompoundParams("soft",   0.028, 0.15, 90.0, 0.008, 0.12, 0.18, 0.72, 2.8, 25, -0.9),
    "medium": TyreCompoundParams("medium", 0.022, 0.12, 85.0, 0.007, 0.14, 0.28, 0.68, 3.0, 30,  0.0),
    "hard":   TyreCompoundParams("hard",   0.014, 0.08, 80.0, 0.005, 0.08, 0.14, 0.78, 2.2, 42,  0.7),
}
SILVERSTONE = TrackConfig(
    name="silverstone", total_laps=52, base_lap_time_s=89.0,
    fuel_load_kg_start=105.0, track_abrasion=0.75, safety_car_base_rate=0.22,
)
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
ACTION = {"stay_out": 0, "pit_soft": 1, "pit_medium": 2, "pit_hard": 3}


def points(pos):
    return POINTS[pos - 1] if 1 <= pos <= 10 else 0


def run_episode(policy, seed):
    env = F1StrategyEnv(SILVERSTONE, COMPOUND_PARAMS, seed=seed)
    obs, _ = env.reset(seed=seed)
    lap, total = 0, 0.0
    while True:
        lap += 1
        obs, reward, terminated, truncated, info = env.step(int(policy(obs, lap)))
        total += reward
        if terminated or truncated:
            return info["position"], total


def evaluate(name, policy, seeds):
    res = [run_episode(policy, s) for s in seeds]
    pos = np.array([p for p, _ in res])
    rew = np.mean([r for _, r in res])
    print(f"{name:36s} E[pos]={pos.mean():5.2f}  win={np.mean(pos == 1) * 100:5.1f}%  "
          f"podium={np.mean(pos <= 3) * 100:5.1f}%  E[pts]={np.mean([points(p) for p in pos]):5.2f}  "
          f"mean_reward={rew:6.3f}")
    return pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--model", default="./models/ppo_silverstone")
    args = parser.parse_args()
    seeds = range(args.seeds)

    model = PPO.load(args.model)
    ppo_pos = evaluate(f"PPO (deterministic, {args.seeds} seeds)",
                       lambda obs, lap: model.predict(obs, deterministic=True)[0], seeds)
    print("  PPO finishing-position distribution:", sorted(collections.Counter(ppo_pos.tolist()).items()))

    evaluate("never pit (stay_out)", lambda obs, lap: ACTION["stay_out"], seeds)

    # Best single-stop scripted strategy, chosen on a held-out 100-seed search set
    search = range(10_000, 10_100)
    best = None
    for lap_stop in range(14, 46, 2):
        for name, act in (("soft", 1), ("medium", 2), ("hard", 3)):
            pol = lambda obs, lap, L=lap_stop, a=act: a if lap == L else 0
            e = np.mean([points(run_episode(pol, s)[0]) for s in search])
            if best is None or e > best[0]:
                best = (e, lap_stop, name, act)
    _, L, name, act = best
    evaluate(f"best scripted: pit_{name} at lap {L}", lambda obs, lap: act if lap == L else 0, seeds)


if __name__ == "__main__":
    main()
