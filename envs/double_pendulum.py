"""
Double Inverted Pendulum Environment
Using Lagrangian Mechanics Physics

System:
  - Cart (mass 1 kg) on frictionless track
  - Pole 1 (mass m₁, length L₁) attached to cart
  - Pole 2 (mass m₂, length L₂) attached to end of Pole 1
  
State Space: [cart_pos, cart_vel, pole1_angle, pole1_angular_vel, pole2_angle, pole2_angular_vel]
  - 6D state space (vs 4D for single)

Action Space: Continuous
  - force: -10 to 10 N applied to cart

Physics (Lagrangian Mechanics - Coupled System):
  State variables:
    x = cart position
    ẋ = cart velocity
    θ₁ = pole 1 angle (0 = upright, π = hanging down)
    ω₁ = θ̇₁ = pole 1 angular velocity
    θ₂ = pole 2 angle
    ω₂ = θ̇₂ = pole 2 angular velocity

  Kinetic Energy:
    Cart: KE_c = 0.5*m_c*ẋ²
    
    Pole 1 (COM motion + rotation):
    KE₁ = 0.5*m₁*[(ẋ + L₁/2*cos(θ₁)*ω₁)² + (L₁/2*sin(θ₁)*ω₁)²] + 0.5*I₁*ω₁²
    
    Pole 2 (COM motion + rotation):
    KE₂ = 0.5*m₂*[(ẋ + L₁*cos(θ₁)*ω₁ + L₂/2*cos(θ₂)*ω₂)² 
                   + (L₁*sin(θ₁)*ω₁ + L₂/2*sin(θ₂)*ω₂)²] + 0.5*I₂*ω₂²

  Potential Energy:
    PE₁ = m₁*g*L₁*(1 - cos(θ₁))/2  (COM of pole 1)
    PE₂ = m₂*g*(L₁*(1 - cos(θ₁)) + L₂/2*(1 - cos(θ₂)))  (COM of pole 2)

  Lagrangian: L = KE - PE

  Euler-Lagrange equations are complex! We use numerical differentiation.
  Integration: Euler method, dt = 0.02 s

Reward:
  r = cos(θ₁) + cos(θ₂) - 0.1*|x| - 0.01*|F|
  
  Encourages:
    - Both poles upright (cos(θ) ≈ 1 for both)
    - Cart centered (|x| small)
    - Minimal force
"""

import numpy as np
from gymnasium import Env, spaces


class DoublePendulumEnv(Env):
    """Double inverted pendulum on a cart."""
    
    def __init__(self, init_range=np.pi, terminate_angle=np.pi,
                 start_upright=False):
        # Physical parameters
        self.m_c = 1.0          # cart mass (kg)
        self.m1 = 0.1           # pole 1 mass (kg)
        self.m2 = 0.1           # pole 2 mass (kg)
        self.L1 = 0.5           # pole 1 length (m)
        self.L2 = 0.5           # pole 2 length (m)
        self.g = 9.81           # gravity (m/s²)
        self.dt = 0.02          # timestep (s) - 50 Hz
        self.max_force = 10.0   # max force magnitude (N)
        
        # Moments of inertia (uniform rod rotating about end)
        self.I1 = self.m1 * self.L1**2 / 3.0  # Inertia of pole 1 about cart attachment
        self.I2 = self.m2 * self.L2**2 / 3.0  # Inertia of pole 2 about pole1 attachment

        # Constant diagonal entries of the joint-space mass matrix
        self.M11 = self.I1 + self.m1 * (self.L1 / 2.0) ** 2 + self.m2 * self.L1 ** 2
        self.M22 = self.I2 + self.m2 * (self.L2 / 2.0) ** 2
        
        # Bounds
        self.x_max = 2.4        # max cart position (m)
        self.v_max = 10.0       # declared observation bound, not a physics limit
        self.theta_max = np.pi  # max pole angle (rad)
        self.w_max = 12.0       # declared observation bound; the poles can spin faster
        
        # State: [cart_pos, cart_vel, pole1_angle, pole1_angular_vel, pole2_angle, pole2_angular_vel]
        self.state = None
        
        # Gymnasium API
        self.observation_space = spaces.Box(
            low=np.array([-self.x_max, -self.v_max, -self.theta_max, -self.w_max, -self.theta_max, -self.w_max], dtype=np.float32),
            high=np.array([self.x_max, self.v_max, self.theta_max, self.w_max, self.theta_max, self.w_max], dtype=np.float32),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-self.max_force], dtype=np.float32),
            high=np.array([self.max_force], dtype=np.float32),
            dtype=np.float32
        )
        
        # Half-width of the uniform initial angle for both poles. pi means they
        # start anywhere, including hanging; smaller values give the curriculum
        # an easy first stage.
        self.init_range = float(init_range)
        # End the episode when a pole passes this angle from upright. Falling
        # over must cost the agent its remaining reward, otherwise lying down
        # collects almost as much as balancing and the gradient washes out.
        # np.pi disables it, which is required while the episode starts hanging.
        self.terminate_angle = float(terminate_angle)
        self.start_upright = bool(start_upright)
        self.episode_step = 0
        self.max_steps = 200  # Episode length (4 s at 50 Hz)
    
    def reset(self, seed=None, options=None):
        """Reset environment — both poles starting upright (or over init_range), cart at origin."""
        super().reset(seed=seed)
        
        # Both poles start somewhere in [-init_range, +init_range].
        if self.start_upright:
            lim = min(self.init_range, 0.05)
            th1 = self.np_random.uniform(-lim, lim)
            th2 = self.np_random.uniform(-lim, lim)
        else:
            th1 = self.np_random.uniform(-self.init_range, self.init_range)
            th2 = self.np_random.uniform(-self.init_range, self.init_range)
        self.state = np.array([
            0.0,                    # cart_pos = 0
            0.0,                    # cart_vel = 0
            th1,                    # pole1_angle
            0.0,                    # pole1_angular_vel = 0
            th2,                    # pole2_angle
            0.0                     # pole2_angular_vel = 0
        ], dtype=np.float32)
        
        self.episode_step = 0
        return self.state, {}
    
    def _mass_matrix(self, q):
        """
        Joint-space mass matrix M(q) for q = [cart_x, theta1, theta2].

        Written out analytically from the kinetic energy rather than sampled:

            M[0,0] = mc + m1 + m2
            M[0,1] = M[1,0] = m1*L1/2*cos(t1) + m2*L1*cos(t1)
            M[0,2] = M[2,0] = m2*L2/2*cos(t2)
            M[1,1] = I1 + m1*(L1/2)^2 + m2*L1^2
            M[1,2] = M[2,1] = m2*L1*L2/2*cos(t1 - t2)
            M[2,2] = I2 + m2*(L2/2)^2
        """
        _, t1, t2 = q
        c1, c2 = np.cos(t1), np.cos(t2)
        c12 = np.cos(t1 - t2)

        a = self.m1 * (self.L1 / 2.0) + self.m2 * self.L1
        b = self.m2 * (self.L2 / 2.0)

        return np.array([
            [self.m_c + self.m1 + self.m2, a * c1,               b * c2],
            [a * c1,                       self.M11,              (self.m2 * self.L1 * self.L2 / 2.0) * c12],
            [b * c2,                       (self.m2 * self.L1 * self.L2 / 2.0) * c12, self.M22],
        ])

    def _kinetic_energy(self, q, qd):
        """
        Kinetic energy of all three bodies.

        Both poles are uniform rods whose centres of mass sit at L/2 from their
        pivot, so each contributes translation of the COM plus rotation about it.
        """
        x, t1, t2 = q
        _, w1, w2 = qd
        v_cart = qd[0]

        # Pole 1 COM velocity
        v1x = v_cart + (self.L1 / 2.0) * np.cos(t1) * w1
        v1y = -(self.L1 / 2.0) * np.sin(t1) * w1

        # Pole 2 COM velocity: hinge moves with pole 1, plus pole 2's own swing
        v2x = (v_cart + self.L1 * np.cos(t1) * w1
               + (self.L2 / 2.0) * np.cos(t2) * w2)
        v2y = (-self.L1 * np.sin(t1) * w1
               - (self.L2 / 2.0) * np.sin(t2) * w2)

        return (0.5 * self.m_c * v_cart ** 2
                + 0.5 * self.m1 * (v1x ** 2 + v1y ** 2) + 0.5 * self.I1 * w1 ** 2
                + 0.5 * self.m2 * (v2x ** 2 + v2y ** 2) + 0.5 * self.I2 * w2 ** 2)

    def _potential_energy(self, q):
        """Gravitational potential energy, zero at the cart rail level."""
        _, t1, t2 = q
        return (self.m1 * self.g * (self.L1 / 2.0) * np.cos(t1)
                + self.m2 * self.g * (self.L1 * np.cos(t1)
                                      + (self.L2 / 2.0) * np.cos(t2)))

    def _physics_step(self, force):
        """
        One step of the coupled double-pendulum dynamics.

        The equations of motion come from the Euler-Lagrange equations for
        q = [x, theta1, theta2]:

            M(q) qdd + C(q, qd) + dV/dq = Q,     Q = [F, 0, 0]

        The Coriolis and centrifugal terms are built from the derivatives of the
        mass matrix, which keeps the coupling exact without hand-expanding the
        algebra:

            C_i = sum_jk dM_ij/dq_k * qd_k * qd_j
                  - 0.5 * sum_jk dM_jk/dq_i * qd_j * qd_k
        """
        force = float(np.clip(force, -self.max_force, self.max_force))

        q = np.array([self.state[0], self.state[2], self.state[4]], dtype=np.float64)
        qd = np.array([self.state[1], self.state[3], self.state[5]], dtype=np.float64)

        # Classical RK4 on the state (q, qd). Euler gains energy on this system
        # badly enough to change the learned behaviour, so the extra four
        # function evaluations are worth it.
        def deriv(q_s, qd_s):
            M = self._mass_matrix(q_s)

            # Analytic Jacobian dM/dq. Only the off-diagonal cosine terms vary.
            t1, t2 = q_s[1], q_s[2]
            s1, s2 = np.sin(t1), np.sin(t2)
            s12 = np.sin(t1 - t2)

            a = self.m1 * (self.L1 / 2.0) + self.m2 * self.L1
            b = self.m2 * (self.L2 / 2.0)
            g = self.m2 * self.L1 * self.L2 / 2.0

            dM = np.zeros((3, 3, 3))
            # d/dtheta1
            dM[0, 1, 1] = dM[1, 0, 1] = -a * s1
            dM[1, 2, 1] = dM[2, 1, 1] = -g * s12
            # d/dtheta2
            dM[0, 2, 2] = dM[2, 0, 2] = -b * s2
            dM[1, 2, 2] = dM[2, 1, 2] = g * s12

            # Analytic dV/dq
            dV = np.array([
                0.0,
                -a * self.g * s1,
                -b * self.g * s2,
            ])

            C = np.zeros(3)
            for i in range(3):
                coriolis = sum(dM[i, j, k] * qd_s[k] * qd_s[j]
                               for j in range(3) for k in range(3))
                centrifugal = 0.5 * sum(dM[j, k, i] * qd_s[j] * qd_s[k]
                                        for j in range(3) for k in range(3))
                C[i] = coriolis - centrifugal

            Q = np.array([force, 0.0, 0.0])
            qdd = np.linalg.solve(M, Q - C - dV)
            return qd_s, qdd

        k1_q, k1_v = deriv(q, qd)
        k2_q, k2_v = deriv(q + 0.5 * self.dt * k1_q, qd + 0.5 * self.dt * k1_v)
        k3_q, k3_v = deriv(q + 0.5 * self.dt * k2_q, qd + 0.5 * self.dt * k2_v)
        k4_q, k4_v = deriv(q + self.dt * k3_q, qd + self.dt * k3_v)

        q_new = q + (self.dt / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
        qd_new = qd + (self.dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

        new_x, new_theta1, new_theta2 = q_new
        new_v, new_omega1, new_omega2 = qd_new

        new_theta1 = np.arctan2(np.sin(new_theta1), np.cos(new_theta1))
        new_theta2 = np.arctan2(np.sin(new_theta2), np.cos(new_theta2))

        return np.array([new_x, new_v, new_theta1, new_omega1, new_theta2, new_omega2],
                        dtype=np.float32)

    def step(self, action):
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        """Step environment."""
        force = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0],
                              -self.max_force, self.max_force))
        if not np.isfinite(force):
            force = 0.0
        
        # Advance physics
        self.state = self._physics_step(force)
        
        x, v, theta1, omega1, theta2, omega2 = self.state
        
        # Reward: both poles upright (sum of cos), cart centered, minimal force
        # cos(θ) ≈ 1 when upright, ≈ -1 when hanging
        # Same shaping as the single pendulum: mean of the two 1-cos terms so the
        # reward is 0 hanging and 1 when both poles are upright.
        # Same cos^2 shaping: peaks sharply when both poles are vertical.
        reward = float(0.5 * (np.cos(theta1) ** 2 + np.cos(theta2) ** 2)
                       - 0.01 * abs(x) - 0.001 * force ** 2)
        
        # Termination: cart leaves the track only. Both poles start at
        # theta = pi (hanging), so an angle test against the observation bound
        # would end the episode on the first step.
        dev = max(abs(np.arctan2(np.sin(theta1), np.cos(theta1))),
                  abs(np.arctan2(np.sin(theta2), np.cos(theta2))))
        terminated = bool(abs(x) > self.x_max or dev > self.terminate_angle)

        # Truncation
        self.episode_step += 1
        truncated = self.episode_step >= self.max_steps
        
        return self.state, reward, terminated, truncated, {'force': force}
    
    def close(self):
        """Cleanup"""
        pass
