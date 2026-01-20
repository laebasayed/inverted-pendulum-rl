"""Generate the figures used in the README from trained checkpoints."""

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

from envs import SinglePendulumEnv, DoublePendulumEnv
from stable_baselines3 import PPO

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

GREEN, ORANGE, GREY = "#2f855a", "#dd6b20", "#a0aec0"


def rollout(env_cls, model, steps=200):
    # Match the environment settings the checkpoint was trained with.
    if env_cls.__name__ == "DoublePendulumEnv":
        env = env_cls(start_upright=True, terminate_angle=0.7)
    else:
        env = env_cls(start_upright=True, terminate_angle=0.7, track_speed=0.6)
    obs, _ = env.reset()
    traj, rewards = [obs.copy()], []
    for _ in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, _ = env.step(action)
        rewards.append(r)
        traj.append(obs.copy())
        if terminated or truncated:
            break
    return np.array(traj), np.array(rewards)


def plot_trajectories():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    # single pendulum: angle from vertical over time
    model = PPO.load("./checkpoints/single_pendulum_final")
    traj, rew = rollout(SinglePendulumEnv, model)
    deg = np.degrees(np.abs(np.arctan2(np.sin(traj[:, 2]), np.cos(traj[:, 2]))))

    ax = axes[0]
    ax.plot(deg, color=GREEN, lw=1.8, label="pole angle from vertical")
    ax.axhline(90, color=GREY, ls=":", lw=1.2, label="horizontal")
    ax.set_xlabel("Step (50 Hz)")
    ax.set_ylabel("Angle from upright (deg)")
    ax.set_title("Single pendulum — pole held upright")
    ax.set_ylim(0, max(5, np.ceil(max(deg.max(), 2))))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.annotate(f"max {deg.max():.1f}°",
                xy=(int(np.argmax(deg)), deg.max()),
                xytext=(int(np.argmax(deg)) + 8, deg.max() + 4),
                fontsize=8, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1))

    # double pendulum: both joint angles
    model2 = PPO.load("./checkpoints/double_pendulum_final")
    traj2, _ = rollout(DoublePendulumEnv, model2)
    ax = axes[1]
    for col, label, colour in ((2, "pole 1", ORANGE), (4, "pole 2", GREEN)):
        d = np.degrees(np.abs(np.arctan2(np.sin(traj2[:, col]), np.cos(traj2[:, col]))))
        ax.plot(d, color=colour, lw=1.5, label=label)
    ax.set_xlabel("Step (50 Hz)")
    ax.set_ylabel("Angle from upright (deg)")
    ax.set_title("Double pendulum — both joints held upright")
    ax.set_ylim(0, max(5, np.ceil(max(deg.max(), 2))))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Trained policy rollouts, deterministic actions", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = os.path.join(OUT, "rollouts.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(rew, color=GREY, lw=0.9, alpha=0.7, label="per-step reward")
    if len(rew) > 10:
        w = max(1, len(rew) // 20)
        ax.plot(np.convolve(rew, np.ones(w) / w, mode="valid"), color=GREEN, lw=2,
                label=f"moving average ({w} steps)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.set_title("Single pendulum — reward during evaluation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(OUT, "rewards.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


def plot_pose_timeline():
    """A filmstrip of the single pendulum swing-up, rendered by the visualiser."""
    from utils import CartPoleVisualizer

    model = PPO.load("./checkpoints/single_pendulum_final")
    traj, _ = rollout(SinglePendulumEnv, model)
    viz = CartPoleVisualizer("single", figsize=(5, 3))

    picks = [0, len(traj) // 8, len(traj) // 4, len(traj) // 2, int(np.argmin(
        np.abs(np.arctan2(np.sin(traj[:, 2]), np.cos(traj[:, 2])))))]

    fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 2.6))
    for ax, i in zip(np.atleast_1d(axes), picks, strict=False):
        ax.imshow(viz.render_frame(traj[i]))
        ax.set_title(f"step {i}\n{np.degrees(abs(np.arctan2(np.sin(traj[i,2]), np.cos(traj[i,2])))):.0f}°",
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("Single pendulum — states along the learned swing-up", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = os.path.join(OUT, "timeline.png")
    fig.savefig(path, dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    plot_trajectories()
    plot_pose_timeline()
