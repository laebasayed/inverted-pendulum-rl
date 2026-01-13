"""
Single Inverted Pendulum Environment
Using Lagrangian Mechanics Physics (Classical Controls)

System:
  - Cart (mass 1 kg) on frictionless track
  - Pole (mass 0.1 kg, length 0.5 m) attached to cart
  
State Space: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
  - cart_pos: position of cart on track (-2.4 to 2.4 m)
  - cart_vel: velocity of cart (-inf to inf m/s)
  - pole_angle: angle from vertical (radians, -π to π)
             0 = upright, π or -π = hanging down
  - pole_angular_vel: angular velocity (rad/s)

Action Space: Continuous
  - force: -10 to 10 N applied to cart

Physics (Lagrangian Mechanics):
  State variables:
    x = cart position
    ẋ = cart velocity
    θ = pole angle (0 = upright, π = hanging down)
    ω = θ̇ = pole angular velocity

  Kinetic Energy:
    KE = 0.5*m_c*ẋ² + 0.5*m_p*[(ẋ + L*cos(θ)*ω)² + (L*sin(θ)*ω)²]

  Potential Energy:
    PE = m_p*g*L*(1 - cos(θ))  [Note: 0 at cart height, negative when hanging]

  Lagrangian: L = KE - PE

  Euler-Lagrange equations yield:
    ẍ = [F + m_p*L*θ̈*cos(θ) - m_p*L*ω²*sin(θ)] / (m_c + m_p)
    θ̈ = [g*sin(θ) - cos(θ)*F - L*ω²*sin(θ)*cos(θ)] / [L*(4/3 - cos²(θ))]

  Integration: Euler method, dt = 0.02 s (50 Hz)

Reward:
  r = cos(θ) - 0.1*|x| - 0.01*|F|
  
  Encourages:
    - θ close to 0 (upright, cos(θ) ≈ 1)
    - x close to 0 (stay centered)
    - Minimal force (energy efficiency)
"""

import numpy as np
from gymnasium import Env, spaces


class SinglePendulumEnv(Env):
    """Single inverted pendulum on a cart."""
    
    def __init__(self, init_range=np.pi, terminate_angle=np.pi,
                 start_upright=False, track_speed=0.0):
        # Physical parameters
        self.m_c = 1.0          # cart mass (kg)
        self.m_p = 0.1          # pole mass (kg)
        self.L = 0.5            # pole length (m)
        self.g = 9.81           # gravity (m/s²)
        self.dt = 0.02          # timestep (s) - 50 Hz
        self.max_force = 10.0   # max force magnitude (N)
        
        # Bounds
        self.x_max = 2.4        # max cart position (m)
        self.v_max = 10.0       # declared observation bound, not a physics limit
        self.theta_max = np.pi  # max pole angle (rad)
        self.w_max = 12.0       # declared observation bound; the pole can spin faster
        
        # State: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
        self.state = None
        
        # Gymnasium API
        self.observation_space = spaces.Box(
            low=np.array([-self.x_max, -self.v_max, -self.theta_max, -self.w_max], dtype=np.float32),
            high=np.array([self.x_max, self.v_max, self.theta_max, self.w_max], dtype=np.float32),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-self.max_force], dtype=np.float32),
            high=np.array([self.max_force], dtype=np.float32),
            dtype=np.float32
        )
        
        # Half-width of the uniform initial pole angle. pi means the pole starts
        # anywhere, including hanging down; smaller values are used to train a
        # curriculum from easy (near upright) to full swing-up.
        self.init_range = float(init_range)
        # End the episode when a pole passes this angle from upright. Falling
        # over must cost the agent its remaining reward, otherwise lying down
        # collects almost as much as balancing and the gradient washes out.
        # np.pi disables it, which is required while the episode starts hanging.
        self.terminate_angle = float(terminate_angle)
        # Starting upright turns the task into pure balancing: the cart has to
        # keep moving while the pole stays vertical, rather than first learning
        # a swing-up.
        self.start_upright = bool(start_upright)
        # When non-zero the task becomes balance-while-travelling: hold the pole
        # vertical and keep the cart cruising at this speed along the track.
        self.track_speed = float(track_speed)
        self.episode_step = 0
        self.max_steps = 200  # Episode length (4 s at 50 Hz)
    
    def reset(self, seed=None, options=None):
        """Reset environment — pole starting upright (or over init_range), cart at origin."""
        super().reset(seed=seed)

        
        # Initial pole angle drawn uniformly from [-init_range, +init_range].
        # 0 is upright, so init_range = pi covers the hanging start.
        if self.start_upright:
            # Small random lean, so the policy has to actively correct rather
            # than sit on a perfect equilibrium.
            theta0 = self.np_random.uniform(-min(self.init_range, 0.05),
                                            min(self.init_range, 0.05))
        else:
            theta0 = self.np_random.uniform(-self.init_range, self.init_range)
        self.state = np.array([
            0.0,                    # cart_pos = 0
            0.0,                    # cart_vel = 0
            theta0,                 # pole_angle
            0.0                     # pole_angular_vel = 0
        ], dtype=np.float32)
        
        self.episode_step = 0
        return self.state, {}
    
    def _physics_step(self, force):
        """
        One step of the cart-pole dynamics.

        Standard equations for a point-mass pole on a driven cart, with theta
        measured from upright:

            temp     = (F + m_p * L * w^2 * sin t) / (m_c + m_p)
            theta_dd = (g * sin t - cos t * temp) / (L * (4/3 - m_p * cos^2 t / (m_c + m_p)))
            x_dd     = temp - m_p * L * theta_dd * cos t / (m_c + m_p)

        The 4/3 factor is the moment of inertia of a uniform rod about its end.
        Earlier versions applied the force through the pole term with the wrong
        sign and the wrong denominator, which made a 5 N push at 0.1 rad produce
        four times the angular acceleration the real system has.
        """
        x, v, theta, omega = self.state

        force = float(np.clip(force, -self.max_force, self.max_force))

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        total_mass = self.m_c + self.m_p
        temp = (force + self.m_p * self.L * omega ** 2 * sin_t) / total_mass

        theta_accel = ((self.g * sin_t - cos_t * temp)
                       / (self.L * (4.0 / 3.0
                                    - self.m_p * cos_t ** 2 / total_mass)))

        x_accel = temp - (self.m_p * self.L * theta_accel * cos_t) / total_mass

        new_v = v + x_accel * self.dt
        new_x = x + new_v * self.dt
        # The track has physical ends, so the cart cannot leave it. Clamping
        # here keeps the returned observation inside its declared bounds; the
        # episode still terminates on the same step.
        if abs(new_x) > self.x_max:
            new_x = float(np.sign(new_x) * self.x_max)
            new_v = 0.0
        new_omega = omega + theta_accel * self.dt
        new_theta = theta + new_omega * self.dt
        new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))

        return np.array([new_x, new_v, new_theta, new_omega], dtype=np.float32)

    def step(self, action):
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        """Step environment."""
        force = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0],
                              -self.max_force, self.max_force))
        if not np.isfinite(force):
            # A NaN or inf action would propagate into the state and never
            # recover. Treat it as zero force instead of poisoning the episode.
            force = 0.0

        self.state = self._physics_step(force)
        x, v, theta, omega = self.state

        # Angle from upright: 0 is balanced, pi is hanging.
        dev = float(abs(np.arctan2(np.sin(theta), np.cos(theta))))

        # Reward for HOLDING the pole up, not for passing through upright.
        # cos^2 peaks sharply at vertical, so a swinging pole scores much lower
        # than one that stays there, and the cart is charged for drifting.
        reward = float(np.cos(theta) ** 2 - 0.001 * force ** 2)

        if self.track_speed:
            # Pay for matching the cruising speed, and push back if the cart
            # drifts towards either end of the track.
            reward -= 0.5 * (v - self.track_speed) ** 2
            reward -= 0.5 * (x / self.x_max) ** 2
        else:
            reward -= 0.01 * abs(x)

        terminated = bool(abs(x) > self.x_max or dev > self.terminate_angle)
        self.episode_step += 1
        truncated = self.episode_step >= self.max_steps

        return self.state, reward, terminated, truncated, {'force': force}

    def close(self):
        """Cleanup"""
        pass
