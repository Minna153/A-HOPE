import sys
sys.path.append("..")
sys.path.append(".")
import time
import os
from shutil import copyfile
import argparse

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard import SummaryWriter

from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.parking_agent import ParkingAgent, HybridAStarPlanner
from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from configs import VALID_SPEED
from env.astar_github.car import Status
from evaluation.eval_utils import eval
from configs import *

def get_obstacles_coords(env):
    """Extracts obstacle coordinates for Hybrid A*."""
    ox, oy = [], []
    for obst in env.map.obstacles:
        x_pts, y_pts = obst.shape.xy
        for i in range(len(x_pts) - 1):
            dist = np.hypot(x_pts[i+1] - x_pts[i], y_pts[i+1] - y_pts[i])
            num_pts = int(dist / 0.2) + 1
            for t in np.linspace(0, 1, num_pts):
                ox.append(x_pts[i] + t * (x_pts[i+1] - x_pts[i]))
                oy.append(y_pts[i] + t * (y_pts[i+1] - y_pts[i]))
    return ox, oy

class SceneManager:
    def __init__(self):
        self.scene_types = {0: 'Normal', 1: 'Complex', 2: 'Extrem', 3: 'dlp'}
        self.target_success_rate = np.array([0.95, 0.95, 0.9, 0.99])
        self.success_record = {i: [] for i in self.scene_types}
        self.scene_record = []
        self.history_horizon = 200
        self.dlp_case_num = 248
        self.case_record = []
        self.case_success_rate = {str(i): [] for i in range(self.dlp_case_num)}

    def choose_scene(self):
        if len(self.scene_record) < self.history_horizon:
            scene_chosen = self._choose_case_uniform()
        else:
            scene_chosen = self._choose_case_worst_perform() if np.random.random() > 0.5 else self._choose_case_uniform()
        self.scene_record.append(scene_chosen)
        return self.scene_types[scene_chosen]

    def _choose_case_uniform(self):
        case_count = np.zeros(len(self.scene_types))
        for i in range(min(len(self.scene_record), self.history_horizon)):
            case_count[self.scene_record[-(i+1)]] += 1
        return np.argmin(case_count)

    def _choose_case_worst_perform(self):
        success_rate = []
        for i in self.success_record:
            recent = self.success_record[i][-250:]
            success_rate.append(np.mean(recent) if recent else 0)
        fail_rate = np.clip(self.target_success_rate - np.array(success_rate), 0.01, 1)
        return np.random.choice(range(len(fail_rate)), p=fail_rate / fail_rate.sum())

    def choose_dlp_case(self):
        if np.random.random() < 0.2 or len(self.case_record) < 500:
            return np.random.randint(0, self.dlp_case_num)
        rates = [np.mean(self.case_success_rate[str(i)][-10:]) if self.case_success_rate[str(i)] else 0 
                 for i in range(self.dlp_case_num)]
        fail_rate = np.clip(1 - np.array(rates), 0.005, 1)
        return np.random.choice(range(self.dlp_case_num), p=fail_rate / fail_rate.sum())

    def update_records(self, scene_name, success, case_id=None):
        scene_id = next(k for k, v in self.scene_types.items() if v == scene_name)
        self.success_record[scene_id].append(success)
        if scene_name == 'dlp' and case_id is not None:
            self.case_success_rate[str(case_id)].append(success)
            self.case_record.append(case_id)

def setup_logger(timestamp):
    # Use absolute path for robustness
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    save_path = os.path.join(base_dir, 'log', 'exp', f'ppo_{timestamp}')
    os.makedirs(save_path, exist_ok=True)
    writer = SummaryWriter(save_path)
    
    configs_src = os.path.join(base_dir, 'src', 'configs.py')
    if os.path.exists(configs_src):
        copyfile(configs_src, os.path.join(save_path, 'configs.txt'))
    return writer, save_path

def train_one_episode(env, agent, scene_manager, writer, episode_idx, global_step, verbose=True):
    scene_chosen = scene_manager.choose_scene()
    case_id = scene_manager.choose_dlp_case() if scene_chosen == 'dlp' else None
    
    obs = env.reset(case_id, None, scene_chosen)
    agent.reset()
    
    # Hybrid A* Planning
    start_pos = [env.vehicle.state.loc.x, env.vehicle.state.loc.y, env.vehicle.state.heading]
    goal_pos = [env.map.dest.loc.x, env.map.dest.loc.y, env.map.dest.heading]
    ox, oy = get_obstacles_coords(env)
    
    path_found = False
    try:
        # Reduced resolution for faster training if needed, or keep as is
        path = agent.planner.plan(start_pos, goal_pos, ox, oy) if agent.planner else None
        if path:
            agent.set_planner_path(path)
            path_found = True
    except Exception as e:
        if verbose: print(f"Planning failed: {e}")

    done = False
    total_reward = 0
    step_num = 0
    reward_info_accum = []
    
    while not done:
        step_num += 1
        global_step += 1
        action, (log_prob, expert_action) = agent.choose_action(obs)
        next_obs, reward, done, info = env.step(action)
        
        # PPO memory: obs, action, reward, done, log_prob, next_obs, expert_action
        agent.push_memory((obs, action, reward, done, log_prob, next_obs, expert_action))
        
        obs = next_obs
        total_reward += reward
        reward_info_accum.append(list(info['reward_info'].values()))
        
        if len(agent.memory) >= agent.configs.batch_size:
            actor_loss, critic_loss = agent.update()
            writer.add_scalar("Loss/Actor", actor_loss, global_step)
            writer.add_scalar("Loss/Critic", critic_loss, global_step)
            if verbose: print(f"  [Update] Episode {episode_idx}, Step {global_step}, Actor Loss: {actor_loss:.4f}")

    success = 1 if info['status'] == Status.ARRIVED else 0
    scene_manager.update_records(scene_chosen, success, case_id)
    
    # Log reward components
    if reward_info_accum:
        avg_reward_info = np.mean(reward_info_accum, axis=0)
        reward_keys = list(info['reward_info'].keys())
        for idx, key in enumerate(reward_keys):
            writer.add_scalar(f"Reward_Component/{key}", avg_reward_info[idx], episode_idx)

    return total_reward, step_num, success, global_step

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent_ckpt', type=str, default=None)
    parser.add_argument('--train_episode', type=int, default=100000)
    parser.add_argument('--eval_episode', type=int, default=2000)
    parser.add_argument('--verbose', type=bool, default=True)
    parser.add_argument('--visualize', type=bool, default=False)
    args = parser.parse_args()

    # Environment setup
    raw_env = CarParking(fps=100, verbose=args.verbose, render_mode='human' if args.visualize else 'rgb_array')
    env = CarParkingWrapper(raw_env)
    
    # Agent setup
    configs = {
        "discrete": False,
        "observation_shape": env.observation_shape,
        "action_dim": env.action_space.shape[0],
        "actor_layers": ACTOR_CONFIGS,
        "critic_layers": CRITIC_CONFIGS,
        "use_guidance": True,
        "guidance_coef": 0.5
    }
    rl_agent = PPO(configs)
    if args.agent_ckpt:
        rl_agent.load(args.agent_ckpt)
    
    planner = HybridAStarPlanner(xy_resolution=0.5, yaw_resolution=np.deg2rad(10.0))
    parking_agent = ParkingAgent(rl_agent, planner)

    # Logging setup
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    writer, save_path = setup_logger(timestamp)
    scene_manager = SceneManager()
    
    reward_history = []
    success_history = []
    best_success_rate = [0.0] * 4
    global_step = 0

    print(f"Starting training. Log saved to {save_path}")
    
    for i in range(args.train_episode):
        tr, steps, succ, global_step = train_one_episode(env, parking_agent, scene_manager, writer, i, global_step, args.verbose)
        reward_history.append(tr)
        success_history.append(succ)
        
        writer.add_scalar("Reward/Total", tr, i)
        writer.add_scalar("Stats/Steps", steps, i)
        writer.add_scalar("Stats/Success", succ, i)
        
        if i % 10 == 0 and i > 0:
            avg_rew = np.mean(reward_history[-50:])
            sr = [np.mean(scene_manager.success_record[k][-100:]) if scene_manager.success_record[k] else 0.0 for k in range(4)]
            
            # Print status
            print(f"Episode {i} | Step {global_step} | Avg Reward: {avg_rew:.2f} | SR: {sr}")
            
            # Tensorboard SR logging
            for k in range(4):
                writer.add_scalar(f"Success_Rate/{scene_manager.scene_types[k]}", sr[k], i)
            
            # Save periodic checkpoint
            if i % 1000 == 0:
                parking_agent.save(os.path.join(save_path, f"PPO_{i}.pt"), params_only=True)
            
            # Save best model
            if all(s >= b for s, b in zip(sr, best_success_rate)) and i > 100:
                best_success_rate = sr
                parking_agent.save(os.path.join(save_path, "PPO_best.pt"), params_only=True)
                with open(os.path.join(save_path, 'best.txt'), 'w') as f:
                    f.write(f"Episode: {i}, SR: {sr}")

    env.close()

if __name__ == "__main__":
    main()
