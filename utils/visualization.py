"""
Visualization utilities for cart-pole systems
Renders 2D diagrams with state information overlay
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


class CartPoleVisualizer:
    """2D visualization for single and double pendulum"""
    
    def __init__(self, env_type='single', figsize=(10, 6)):
        """
        Args:
            env_type: 'single' or 'double'
            figsize: figure size (width, height)
        """
        self.env_type = env_type
        self.figsize = figsize
        self.fig = None
        self.ax = None
    
    def render_frame(self, state, reward=0.0, info=None):
        """
        Render a single frame of the simulation.
        
        Args:
            state: observation array
            reward: current reward value
            info: optional dict with additional info
            
        Returns:
            numpy array (RGB image) or None
        """
        if self.env_type == 'single':
            return self._render_single(state, reward, info)
        else:
            return self._render_double(state, reward, info)
    
    def _render_single(self, state, reward=0.0, info=None):
        """Render single pendulum"""
        x, v, theta, omega = state[:4]
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize, dpi=80)
        
        # ===== DRAWING SETUP =====
        # Track
        ax.plot([-3, 3], [0, 0], 'k-', linewidth=3, label='Track')
        ax.plot([-3, -2.8], [0, 0], 'k-', linewidth=2)
        ax.plot([-2.6, -2.4], [0, 0], 'k-', linewidth=2)
        for i in np.arange(-2.8, 3, 0.2):
            ax.plot([i, i], [0, -0.1], 'k-', linewidth=1)
        
        # Cart
        cart_width = 0.4
        cart_height = 0.2
        cart = Rectangle((x - cart_width/2, -cart_height/2), 
                        cart_width, cart_height, 
                        fill=True, facecolor='steelblue', edgecolor='black', linewidth=2)
        ax.add_patch(cart)
        
        # Wheels
        wheel_radius = 0.08
        wheel_left = plt.Circle((x - cart_width/2 + 0.1, -wheel_radius), 
                               wheel_radius, fill=False, edgecolor='black', linewidth=2)
        wheel_right = plt.Circle((x + cart_width/2 - 0.1, -wheel_radius), 
                                wheel_radius, fill=False, edgecolor='black', linewidth=2)
        ax.add_patch(wheel_left)
        ax.add_patch(wheel_right)
        
        # Pole
        pole_length = 0.5
        pole_top_x = x + pole_length * np.sin(theta)
        pole_top_y = pole_length * np.cos(theta)  # cos because θ=0 is upright
        
        ax.plot([x, pole_top_x], [0, pole_top_y], 'g-', linewidth=4, label='Pole')
        
        # Joint circle
        joint_circle = plt.Circle((x, 0), 0.05, fill=True, facecolor='red', 
                                 edgecolor='darkred', linewidth=1.5)
        ax.add_patch(joint_circle)
        
        # Pole tip
        tip_circle = plt.Circle((pole_top_x, pole_top_y), 0.04, fill=True, 
                               facecolor='orange', edgecolor='darkorange', linewidth=1.5)
        ax.add_patch(tip_circle)
        
        # ===== COORDINATE SYSTEM =====
        # Origin marker
        ax.plot([0], [0], 'k+', markersize=15, markeredgewidth=2)
        
        # ===== AXES SETUP =====
        ax.set_xlim(-3, 3)
        ax.set_ylim(-1.5, 1.2)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Position (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Height (m)', fontsize=12, fontweight='bold')
        ax.set_title('Single Inverted Pendulum', fontsize=14, fontweight='bold')
        
        # ===== STATE INFORMATION PANEL =====
        info_text = (
            f"Cart Position: {x:6.3f} m\n"
            f"Cart Velocity: {v:6.3f} m/s\n"
            f"Pole Angle: {np.degrees(theta):6.1f}° ({theta/np.pi:5.2f}π)\n"
            f"Angular Vel: {omega:6.3f} rad/s\n"
            f"─────────────────────────────\n"
            f"Reward: {reward:7.4f}"
        )
        
        # Text box with info
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', fontfamily='monospace', bbox=props)
        
        # Goal indicator
        if np.abs(theta) < 0.2 and np.abs(x) < 0.5:  # Near upright and centered
            ax.text(0.98, 0.95, '✓ BALANCED!', transform=ax.transAxes, 
                   fontsize=12, ha='right', color='green', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Convert to image
        canvas = fig.canvas
        canvas.draw()
        # tostring_rgb() was removed in matplotlib 3.10; buffer_rgba works on
        # both the pinned era version and older ones.
        image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        
        plt.close(fig)
        return image
    
    def _render_double(self, state, reward=0.0, info=None):
        """Render double pendulum"""
        x, v, theta1, omega1, theta2, omega2 = state[:6]
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize, dpi=80)
        
        # ===== DRAWING SETUP =====
        # Track
        ax.plot([-3, 3], [0, 0], 'k-', linewidth=3, label='Track')
        ax.plot([-3, -2.8], [0, 0], 'k-', linewidth=2)
        ax.plot([-2.6, -2.4], [0, 0], 'k-', linewidth=2)
        for i in np.arange(-2.8, 3, 0.2):
            ax.plot([i, i], [0, -0.1], 'k-', linewidth=1)
        
        # Cart
        cart_width = 0.4
        cart_height = 0.2
        cart = Rectangle((x - cart_width/2, -cart_height/2), 
                        cart_width, cart_height, 
                        fill=True, facecolor='steelblue', edgecolor='black', linewidth=2)
        ax.add_patch(cart)
        
        # Wheels
        wheel_radius = 0.08
        wheel_left = plt.Circle((x - cart_width/2 + 0.1, -wheel_radius), 
                               wheel_radius, fill=False, edgecolor='black', linewidth=2)
        wheel_right = plt.Circle((x + cart_width/2 - 0.1, -wheel_radius), 
                                wheel_radius, fill=False, edgecolor='black', linewidth=2)
        ax.add_patch(wheel_left)
        ax.add_patch(wheel_right)
        
        # Pole 1
        L1 = 0.5
        pole1_top_x = x + L1 * np.sin(theta1)
        pole1_top_y = L1 * np.cos(theta1)
        
        ax.plot([x, pole1_top_x], [0, pole1_top_y], 'g-', linewidth=4, label='Pole 1')
        
        # Joint 1 circle
        joint1_circle = plt.Circle((x, 0), 0.05, fill=True, facecolor='red', 
                                  edgecolor='darkred', linewidth=1.5)
        ax.add_patch(joint1_circle)
        
        # Joint 2 circle (between poles)
        joint2_circle = plt.Circle((pole1_top_x, pole1_top_y), 0.05, fill=True, 
                                  facecolor='red', edgecolor='darkred', linewidth=1.5)
        ax.add_patch(joint2_circle)
        
        # Pole 2
        L2 = 0.5
        pole2_top_x = pole1_top_x + L2 * np.sin(theta2)
        pole2_top_y = pole1_top_y + L2 * np.cos(theta2)
        
        ax.plot([pole1_top_x, pole2_top_x], [pole1_top_y, pole2_top_y], 
               'c-', linewidth=4, label='Pole 2')
        
        # Pole 2 tip
        tip_circle = plt.Circle((pole2_top_x, pole2_top_y), 0.04, fill=True, 
                               facecolor='orange', edgecolor='darkorange', linewidth=1.5)
        ax.add_patch(tip_circle)
        
        # ===== AXES SETUP =====
        ax.set_xlim(-3, 3)
        ax.set_ylim(-1.5, 2.2)  # Taller for double pendulum
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Position (m)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Height (m)', fontsize=12, fontweight='bold')
        ax.set_title('Double Inverted Pendulum', fontsize=14, fontweight='bold')
        
        # ===== STATE INFORMATION PANEL =====
        info_text = (
            f"Cart Position: {x:6.3f} m\n"
            f"Cart Velocity: {v:6.3f} m/s\n"
            f"Pole 1 Angle: {np.degrees(theta1):6.1f}° ({theta1/np.pi:5.2f}π)\n"
            f"  Angular Vel: {omega1:6.3f} rad/s\n"
            f"Pole 2 Angle: {np.degrees(theta2):6.1f}° ({theta2/np.pi:5.2f}π)\n"
            f"  Angular Vel: {omega2:6.3f} rad/s\n"
            f"─────────────────────────────\n"
            f"Reward: {reward:7.4f}"
        )
        
        # Text box with info
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', fontfamily='monospace', bbox=props)
        
        # Goal indicator
        if (np.abs(theta1) < 0.2 and np.abs(theta2) < 0.2 and np.abs(x) < 0.5):
            ax.text(0.98, 0.95, '✓ BALANCED!', transform=ax.transAxes, 
                   fontsize=12, ha='right', color='green', fontweight='bold',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Convert to image
        canvas = fig.canvas
        canvas.draw()
        # tostring_rgb() was removed in matplotlib 3.10; buffer_rgba works on
        # both the pinned era version and older ones.
        image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        
        plt.close(fig)
        return image
