"""
Training script for Inverted Pendulum RL
Supports both single pendulum (single) and double pendulum (double)
"""

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
import os
from pathlib import Path

# Cruising speed the single pendulum is asked to hold while balancing.
TRACK_SPEED = 0.6


def train_agent(env_type='single', total_timesteps=100000, save_path='./checkpoints',
                seed=0):
    """
    Train an RL agent on inverted pendulum task.
    
    Args:
        env_type: 'single' or 'double'
        total_timesteps: total training steps
        save_path: directory to save checkpoints
        
    Returns:
        trained model
    """
    
    # Build the same task the committed checkpoints were trained on: starting
    # upright, terminating on a fall, and for the single pendulum tracking a
    # cruising speed along the track. Using the bare defaults here would train
    # a different problem than the one in evaluate.py.
    if env_type == 'single':
        from envs import SinglePendulumEnv
        env = SinglePendulumEnv(start_upright=True, terminate_angle=0.7,
                                track_speed=TRACK_SPEED)
        env_name = 'Single Pendulum'
    else:
        from envs import DoublePendulumEnv
        env = DoublePendulumEnv(start_upright=True, terminate_angle=0.7)
        env_name = 'Double Pendulum'
    
    print(f"\n{'='*60}")
    print(f"  TRAINING: {env_name}")
    print(f"{'='*60}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Seed everything that affects the run, so a result can be repeated.
    from stable_baselines3.common.utils import set_random_seed
    set_random_seed(seed)

    # Wrap environment
    vec_env = DummyVecEnv([lambda: env])
    
    # Create checkpoint directory
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=save_path,
        name_prefix=f'{env_type}_pendulum'
    )
    
    # Create PPO model
    print("\n✓ Creating PPO agent...")
    model = PPO(
        'MlpPolicy',
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        seed=seed,
        verbose=1
    )
    
    print("✓ PPO agent created")
    print(f"\nStarting training ({total_timesteps:,} steps)...")
    print("This may take a few minutes...\n")
    
    # Train
    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,
        progress_bar=True
    )
    
    # Save final model
    final_model_path = os.path.join(save_path, f'{env_type}_pendulum_final')
    model.save(final_model_path)
    
    print(f"\n{'='*60}")
    print("✓ Training Complete!")
    print(f"✓ Final model saved: {final_model_path}.zip")
    print(f"{'='*60}\n")
    
    return model, env


if __name__ == '__main__':
    # Example: Train single pendulum
    import argparse
    
    parser = argparse.ArgumentParser(description='Train RL agent on inverted pendulum')
    parser.add_argument('--task', type=str, default='single', choices=['single', 'double'],
                       help='Task: single or double pendulum')
    parser.add_argument('--timesteps', type=int, default=900000,
                       help='Total training timesteps')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed, for reproducible runs')

    args = parser.parse_args()
    
    train_agent(
        env_type=args.task,
        total_timesteps=args.timesteps,
        save_path=args.checkpoint_dir,
        seed=args.seed
    )
