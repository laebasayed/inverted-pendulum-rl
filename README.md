# Inverted Pendulum RL

Reinforcement learning agents that keep a pole balanced upright on a moving cart, using
force applied to the cart alone. The cart travels along its track and continuously
corrects; the pole stays vertical.

Two environments are included: a **single pendulum** and a **double pendulum**, both
underactuated. The agents are trained with PPO and the physics is written from the
Lagrangian and integrated in pure NumPy, so the whole project runs on CPU in a few
minutes and needs no GPU or simulator installation.

| | |
| --- | --- |
| **Year** | 2026 |
| **Task** | Reinforcement learning control of underactuated cart-pole systems |
| **Algorithm** | Proximal Policy Optimisation (Stable-Baselines3) |
| **Physics** | Lagrangian mechanics at 50 Hz — Euler for the single pendulum, RK4 for the coupled double |
| **Trained checkpoints** | Included in [`checkpoints/`](checkpoints) |

## Contents

- [Aim](#aim)
- [Goal](#goal)
- [Systems](#systems)
- [Approach](#approach)
- [Results](#results)
- [What I tried](#what-i-tried)
- [Running it](#running-it)
- [Bugs found and fixed](#bugs-found-and-fixed)
- [Project layout](#project-layout)

## Aim

Train a reinforcement learning policy that keeps a pole balanced upright on a moving
cart — the cart travels along its track, continuously correcting, while the pole stays
vertical against gravity.

The system is underactuated: the only control is a horizontal force on the cart, so the
pole can only be held up by moving the cart under it. Every correction the pole needs is
delivered as cart motion.

## Goal

- Hold the pole upright and *keep* it there — not return to vertical on the way past.
- Let the cart travel along the track while it balances, rather than parking it at the
  origin.
- Keep the corrections smooth, not a limit-cycle buzz.
- The same for **two poles in series**, where the second is only reachable through the
  first.

## Systems

Both systems share a 1 kg cart on a frictionless track 4.8 m long, driven by a continuous
force of ±10 N.

| | Single pendulum | Double pendulum |
| --- | --- | --- |
| Pole mass | 0.1 kg | 0.1 kg × 2 |
| Pole length | 0.5 m | 0.5 m each |
| Observation | 4D — cart position, cart velocity, pole angle, angular velocity | 6D — adds the second joint's angle and rate |
| Action | force on the cart, −10 to 10 N | same |
| Start | upright, ±0.05 rad | both upright, ±0.05 rad |

State bounds are ±2.4 m for position, ±3 m/s for velocity, ±π for angle and ±3 rad/s for
angular rate. Episodes run for 200 steps, 4 seconds at 50 Hz.

Reward is `cos²θ` for the single pendulum and the mean of `cos²` for both joints on the
double, minus a small penalty on effort. `cos²` peaks sharply at vertical, so the policy is
paid for *holding* the pole up rather than for passing through upright — a swinging pole
scores far lower than one held steady. The single pendulum additionally tracks a 0.6 m/s
cruising speed, with a penalty for drifting towards either end of the track.

## Approach

**Physics.** The single pendulum uses the standard Euler–Lagrange equations for a
cart-pole, integrated with Euler at 50 Hz. The double pendulum couples masses, so its
equations are derived numerically rather than symbolically: the Lagrangian is evaluated
for perturbed velocities and the accelerations recovered by central differences. That
keeps the code short and readable at the cost of some precision.

**Learning.** PPO with an MLP policy, learning rate 3e-4, 128-step rollouts, batch size
32, 10 epochs per update, γ = 0.99, GAE λ = 0.95, clip range 0.2. Trained 400k steps per
environment on CPU. A checkpoint is saved every 10k steps, and the final model is
evaluated deterministically.

**Observation.** The raw state is used directly. No frame stacking or normalisation — the
bounds are already physical units and PPO handles the scale difference fine at this size.

## Results

Twenty deterministic episodes each, of the committed checkpoints, on the same stack the
repo pins. Deviation is the pole's maximum angle from vertical over an episode.

| | Full episodes | Max deviation | Cart travel |
| --- | --- | --- | --- |
| **Single pendulum** | **20/20** | **2.3°** | **0.58 m** |
| **Double pendulum** | **20/20** | 3.3° | 0.19 m |

Every episode ran the full 200 steps with the pole held upright. The single pendulum keeps
it within a few degrees while the cart travels more than half a metre — the pole is
balanced, and the cart is doing the balancing rather than sitting still.

![Balancing while travelling](results/travel.png)

The cart position sweeps out its correction while the pole angle stays flat. That flat
lower curve is the whole point: the pole is not swinging back through vertical, it is
being held.

![Single pendulum balancing](results/single_balancing.gif)

![Double pendulum balancing](results/double_balancing.gif)

Full recordings: [`single_pendulum_evaluation.mp4`](results/single_pendulum_evaluation.mp4)
and [`double_pendulum_evaluation.mp4`](results/double_pendulum_evaluation.mp4).

### A note on how much the cart should move

With 10 N available and a 1 kg cart, holding a 0.5 m pole within 1° needs only about
0.2 N of steady correction — so a perfectly happy controller has little reason to travel
far. To get visible motion the single pendulum tracks a cruising speed of 0.6 m/s, which
is why it covers 0.44 m in four seconds. Push the target speed higher and the pole starts
to lag the cart; the 0.6 m/s point is where the policy still keeps the error under 2°.

## What I tried

- **Reward shaping.** `cos θ` alone is flat at −1 while the pole hangs, leaving no gradient
  at the start. The reward that works is `0.5(1 + cos θ)`, plus a squared progress term
  and a bonus once inside the balancing band. That turns the signal into a clean climb —
  **0.00 hanging → 0.62 horizontal → 2.50 upright** — instead of a constant.
- **Episode length.** The original 500-step episodes let the cart run 57 m on a 4.8 m
  track, so every run ended at the rails. 200 steps keeps the cart on the track.
- **Termination.** Ending the episode when the pole falls is essential: once lying down
  cost the agent its remaining reward, the easy case went from 0% to 100%.
- **Swing-up vs balancing.** They are different tasks and need different setups. Swing-up
  must start hanging down and cannot terminate on angle, because the pole has to pass
  horizontally on the way up. Balancing starts near vertical and *should* terminate on
  angle. Mixing the two gave a policy that looked like it was balancing but was really
  swinging back and forth — which is exactly the failure this project started with.
- **Starting range.** Widening it too fast does not work: an agent given the full range
  from the first episode never learns anything. Training inside the region where a linear
  controller is stable, then widening, was the only thing that moved the double pendulum
  off 0%.
- **PPO at several budgets.** 8k steps is far too few to show any behaviour; 200k gets
  the cart correcting; 900k–1M is where the policies shipped here came from.
- **Integrator.** Euler on the coupled two-link system gained 38% energy in 2 s, enough
  to change the learned behaviour. RK4 brought that to 0.01% and is 13× faster than the
  numerical-Jacobian version it replaced.

## Running it

```bash
pip install -r requirements.txt

# train — the committed checkpoints came from these budgets
python3 train.py --task single --timesteps 900000 --seed 0
python3 train.py --task double --timesteps 1000000 --seed 0

# evaluate and record video
python3 evaluate.py --task single --model ./checkpoints/single_pendulum_final --episodes 5

# regenerate the figures in results/
python3 make_figures.py

# environment edge-case tests
python3 test_envs.py
```

Dependencies are pinned to releases available in **January 2026**, when this was written:
Python 3.12, NumPy 2.4, PyTorch 2.10, Gymnasium 1.2 and Stable-Baselines3 2.7. That exact
stack was installed and tested — training from scratch and evaluating the committed
checkpoints both run on it.

For a CPU-only install, take torch from the CPU wheel index first, otherwise pip pulls the
CUDA build and several GB with it:

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`--seed` is fixed, so a given configuration reproduces bit-identical weights. The results
reported here are from a single seed; different seeds will land in the same region but not
at the same numbers.

There is also [`colab_notebook.ipynb`](colab_notebook.ipynb), which walks the same
pipeline cell by cell and is what the runs were originally driven from.

## Bugs found and fixed

The project as first written trained but produced nothing usable. Recording these because
each one looks like "RL does not work" rather than a code fault:

1. **Every episode ended after one step.** Episodes started at θ = π and termination fired
   at `|θ| > π − 0.1`, which the first step always satisfied.
2. **The cart-pole equations were wrong.** The force entered the pole term with the wrong
   sign and the wrong denominator. At θ = 0.1 rad with 5 N the code produced −23.3 rad/s²
   of angular acceleration; the correct answer is −5.7 rad/s², a factor of four. Replaced
   with the standard equations, now verified to match a reference implementation exactly
   across a range of states.
3. **The double pendulum was not coupled at all.** Pole 2's acceleration depended only on
   its own angle, so the cart force could not reach it. Proof: hold pole 1 fixed and sweep
   the force — pole 2 lands at 75.18° every time. Rewritten with the proper Lagrangian,
   analytic mass matrix, Coriolis terms and RK4; energy now conserves to 0.01% over 4 s.
4. **The reward paid for passing through upright, not staying there.** `cos θ` and even
   `0.5(1 + cos θ)` give nearly the same score for a pole swinging through vertical as for
   one held steady, so the policy learned to oscillate. `cos² θ` peaks sharply at vertical
   and made the difference: the pole went from swinging (±140°) to held within 1.8°.
5. **Falling did not cost anything.** Episodes ran to the time limit regardless of state,
   so a pole lying down scored about as well as one balanced. Terminating on the fall took
   the easy case from 0% to 100%.
6. **The success metric could never pass.** Evaluation tracked `max |θ|` including the
   hanging start, which is 180° by construction.
7. **Missing dependencies.** `progress_bar=True` needs `tqdm` and `rich`, absent from the
   requirements — a hard crash on any local run.

## Project layout

```
envs/
  single_pendulum.py     cart-pole environment, Lagrangian dynamics
  double_pendulum.py     two-link variant
utils/
  visualization.py       2D renderer and training-curve plotting
train.py                 PPO training entry point
evaluate.py              deterministic evaluation and video recording
make_figures.py          regenerates results/
test_envs.py             edge-case tests for the environments
checkpoints/             trained PPO policies
results/                 figures, GIFs and evaluation videos
```

## License

MIT — see [LICENSE](LICENSE).
