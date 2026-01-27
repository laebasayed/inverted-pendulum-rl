"""
Evaluation and video generation script
Records episodes and saves as MP4 video with state visualization
"""

import numpy as np
from stable_baselines3 import PPO


def angle_from_upright(theta):
    """Smallest absolute angle from vertical, in radians."""
    return float(abs(np.arctan2(np.sin(theta), np.cos(theta))))
import os
import imageio
from pathlib import Path


def evaluate_agent(env_type='single', model_path=None, num_episodes=5, save_video=True, video_path='./videos'):
    """
    Evaluate trained agent and optionally generate video.
    
    Args:
        env_type: 'single' or 'double'
        model_path: path to trained model (without .zip)
        num_episodes: number of episodes to evaluate
        save_video: whether to save as MP4
        video_path: directory for video output
        
    Returns:
        results dict with episode statistics
    """
    
    # Import environment
    # Use the same settings the checkpoints were trained with, otherwise the
    # evaluation is measuring a different task than the one that was learned.
    if env_type == 'single':
        from envs import SinglePendulumEnv
        env = SinglePendulumEnv(start_upright=True, terminate_angle=0.7,
                                track_speed=0.6)
        env_name = 'Single Pendulum'
    else:
        from envs import DoublePendulumEnv
        env = DoublePendulumEnv(start_upright=True, terminate_angle=0.7)
        env_name = 'Double Pendulum'
    
    # Import visualization
    from utils import CartPoleVisualizer
    
    print(f"\n{'='*60}")
    print(f"  EVALUATION: {env_name}")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Episodes: {num_episodes}")
    
    # Load model
    if model_path is None:
        # Auto-find last model
        checkpoint_dir = './checkpoints'
        if os.path.exists(checkpoint_dir):
            files = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.zip')])
            if files:
                model_path = os.path.join(checkpoint_dir, files[-1][:-4])  # Remove .zip
    
    if model_path and os.path.exists(f"{model_path}.zip"):
        model = PPO.load(model_path)
        print(f"✓ Model loaded: {model_path}")
    else:
        print("✗ Model not found. Using random policy for demo.")
        model = None
    
    # Setup visualization
    visualizer = CartPoleVisualizer(env_type=env_type)
    angle_threshold = 0.5  # radians, about 28.6 degrees from vertical
    video_frames = [] if save_video else None
    
    # Stats tracking
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    print(f"\nRunning {num_episodes} evaluation episodes...\n")
    
    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0.0
        episode_length = 0
        min_angle = np.pi
        upright_steps = 0
        
        done = False
        while not done:
            # Policy prediction
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            else:
                # Random action for demo
                action = env.action_space.sample()
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            episode_length += 1
            
            # Track how close to upright the policy got, and how long it held it.
            if env_type == 'single':
                angles = [angle_from_upright(obs[2])]
            else:
                angles = [angle_from_upright(obs[2]), angle_from_upright(obs[4])]

            dev = max(angles)
            min_angle = min(min_angle, dev)
            if dev < angle_threshold:
                upright_steps += 1
            
            # Render frame
            if save_video:
                frame = visualizer.render_frame(obs, reward=episode_reward)
                if frame is not None:
                    video_frames.append(frame)
        
        # Episode summary
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Success: the agent got within the threshold of upright and held it
        # for at least a quarter of the episode.
        if upright_steps >= max(1, episode_length // 4):
            success_count += 1
            success_marker = "✓"
        else:
            success_marker = "✗"

        print(f"Episode {episode+1:2d}: Length={episode_length:3d}, Reward={episode_reward:7.2f}, "
              f"Closest={np.degrees(min_angle):5.1f}°, Upright={upright_steps:3d} steps {success_marker}")
    
    # Statistics
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"{'='*60}")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f} steps")
    print(f"Success Rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")
    print(f"Max Episode Length: {max(episode_lengths)} steps")
    print(f"Min Episode Length: {min(episode_lengths)} steps")
    
    # Save video if requested
    if save_video and video_frames:
        Path(video_path).mkdir(parents=True, exist_ok=True)
        
        video_file = os.path.join(video_path, f'{env_type}_pendulum_evaluation.mp4')
        
        print(f"\n✓ Saving video ({len(video_frames)} frames)...")
        imageio.mimsave(video_file, video_frames, fps=30, codec='h264')
        print(f"✓ Video saved: {video_file}")
        
        file_size = os.path.getsize(video_file) / (1024*1024)  # MB
        print(f"  File size: {file_size:.1f} MB")
    
    print(f"{'='*60}\n")
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'success_rate': success_count / num_episodes,
        'mean_reward': np.mean(episode_rewards),
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate RL agent on inverted pendulum')
    parser.add_argument('--task', type=str, default='single', choices=['single', 'double'],
                       help='Task: single or double pendulum')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model (without .zip extension)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of evaluation episodes')
    parser.add_argument('--video', action='store_true', default=True,
                       help='Save video')
    parser.add_argument('--video-dir', type=str, default='./videos',
                       help='Directory to save videos')
    
    args = parser.parse_args()
    
    evaluate_agent(
        env_type=args.task,
        model_path=args.model,
        num_episodes=args.episodes,
        save_video=args.video,
        video_path=args.video_dir
    )
