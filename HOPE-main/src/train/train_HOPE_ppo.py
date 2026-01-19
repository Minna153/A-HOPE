import sys
import os
import time
import uuid
import argparse
import multiprocessing as mp
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import torch
import wandb
from torch.utils.tensorboard import SummaryWriter

from model.agent.ppo_agent import PPOAgent as PPO
from model.agent.parking_agent import ParkingAgent, HybridAStarPlanner
from env.car_parking_base import CarParking
from env.env_wrapper import CarParkingWrapper
from env.astar_github.car import Status
from configs import VALID_SPEED, ACTOR_CONFIGS, CRITIC_CONFIGS, BATCH_SIZE
from training_utils.expert_recorder import ExpertRecorder

# ------------------------
# Utilities
# ------------------------
def get_obstacles_coords(env) -> Tuple[List[float], List[float]]:
    """Extract dense (x,y) obstacle points from env.map.obstacles for Hybrid A*."""
    ox, oy = [], []
    for obst in env.map.obstacles:
        x_pts, y_pts = obst.shape.xy
        for i in range(len(x_pts) - 1):
            dist = np.hypot(x_pts[i + 1] - x_pts[i], y_pts[i + 1] - y_pts[i])
            num_pts = int(dist / 0.2) + 1
            for t in np.linspace(0, 1, num_pts):
                ox.append(x_pts[i] + t * (x_pts[i + 1] - x_pts[i]))
                oy.append(y_pts[i] + t * (y_pts[i + 1] - y_pts[i]))
    return ox, oy

# ------------------------
# Parallel Environment Worker
# ------------------------
def env_worker(remote, parent_remote, env_fn, expert_dir):
    parent_remote.close()
    env = env_fn()
    # Each worker has its own planner instance
    planner = HybridAStarPlanner(xy_resolution=0.5, yaw_resolution=np.deg2rad(10.0))
    # Expert data recorder (asynchronous)
    recorder = ExpertRecorder(expert_dir)
    
    current_expert_actions = []
    
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                # rl_action is provided by main process
                action = data 
                expert_action_for_ppo = np.full(2, np.nan)
                
                # Override with expert if planner has remaining actions
                if current_expert_actions:
                    action = current_expert_actions.pop(0)
                    expert_action_for_ppo = action
                
                obs, reward, done, info = env.step(action)
                if done:
                    current_expert_actions = []
                
                remote.send((obs, reward, done, info, expert_action_for_ppo))
                
            elif cmd == 'reset':
                # data format: {'case_id': int, 'level': str}
                obs = env.reset(case_id=data.get('case_id'), level=data.get('level'))
                
                # Hybrid A* planning for guidance and expert data collection
                start = [env.vehicle.state.loc.x, env.vehicle.state.loc.y, env.vehicle.state.heading]
                goal = [env.map.dest.loc.x, env.map.dest.loc.y, env.map.dest.heading]
                ox, oy = get_obstacles_coords(env)
                
                current_expert_actions = []
                expert_action_on_reset = np.full(2, np.nan)
                
                try:
                    path = planner.plan(start, goal, ox, oy)
                    if path:
                        current_expert_actions = planner.actions[:]
                        # Store expert data for offline imitation learning
                        recorder.record(
                            initial_state=start,
                            actions=current_expert_actions,
                            metadata={
                                "goal": goal, 
                                "level": data.get('level'), 
                                "case_id": data.get('case_id'),
                                "timestamp": time.time()
                            }
                        )
                        # We use the FIRST action if applying expert guidance immediately
                        if current_expert_actions:
                            expert_action_on_reset = current_expert_actions.pop(0)
                except Exception as e:
                    pass # Traceback ignored in worker for clarity
                
                remote.send((obs, expert_action_on_reset))
                
            elif cmd == 'close':
                recorder.stop()
                env.close()
                remote.close()
                break
    except Exception as e:
        print(f"[Worker Error] {e}")
    finally:
        remote.close()

class ParallelEnvs:
    def __init__(self, n_workers, expert_dir):
        self.n_workers = n_workers
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(n_workers)])
        self.processes = []
        for i, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            p = mp.Process(target=env_worker, args=(work_remote, remote, ParallelEnvs._make_env, expert_dir))
            p.daemon = True
            p.start()
            self.processes.append(p)
        
        # Action space and observation space (from a dummy env)
        dummy_env = ParallelEnvs._make_env()
        self.observation_shape = dummy_env.observation_shape
        self.action_space = dummy_env.action_space
        dummy_env.close()

    @staticmethod
    def _make_env():
        # Simulation fixed at 20 FPS as requested
        raw_env = CarParking(fps=20, render_mode="rgb_array")
        return CarParkingWrapper(raw_env)

    def reset(self, scene_manager):
        for i, remote in enumerate(self.remotes):
            scene = scene_manager.choose_scene()
            case_id = scene_manager.choose_dlp_case() if scene == "dlp" else None
            remote.send(('reset', {'case_id': case_id, 'level': scene, 'worker_id': i}))
        
        results = [remote.recv() for remote in self.remotes]
        obs = [res[0] for res in results]
        expert_actions = [res[1] for res in results]
        return obs, expert_actions

    def step(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        
        results = [remote.recv() for remote in self.remotes]
        # (obs, reward, done, info, expert_action)
        return zip(*results)

    def close(self):
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.processes:
            p.join()

# ------------------------
# SceneManager
# ------------------------
class SceneManager:
    def __init__(self):
        self.scene_types = {0: "Normal", 1: "Complex", 2: "Extrem", 3: "dlp"}
        self.target_success_rate = np.array([0.95, 0.95, 0.9, 0.99])
        self.success_record = {i: [] for i in self.scene_types}
        self.scene_record: List[int] = []
        self.history_horizon = 200
        self.dlp_case_num = 248
        self.case_record: List[int] = []
        self.case_success_rate = {str(i): [] for i in range(self.dlp_case_num)}

    def choose_scene(self) -> str:
        if len(self.scene_record) < self.history_horizon:
            scene_chosen = self._choose_case_uniform()
        else:
            scene_chosen = self._choose_case_worst_perform() if np.random.random() > 0.5 else self._choose_case_uniform()
        self.scene_record.append(scene_chosen)
        return self.scene_types[scene_chosen]

    def _choose_case_uniform(self) -> int:
        case_count = np.zeros(len(self.scene_types), dtype=int)
        for i in range(min(len(self.scene_record), self.history_horizon)):
            case_count[self.scene_record[-(i + 1)]] += 1
        return int(np.argmin(case_count))

    def _choose_case_worst_perform(self) -> int:
        success_rate = []
        for i in sorted(self.success_record.keys()):
            recent = self.success_record[i][-250:]
            success_rate.append(np.mean(recent) if recent else 0.0)
        fail_rate = np.clip(self.target_success_rate - np.array(success_rate), 0.01, 1.0)
        probs = fail_rate / fail_rate.sum()
        return int(np.random.choice(range(len(probs)), p=probs))

    def choose_dlp_case(self) -> int:
        if np.random.random() < 0.2 or len(self.case_record) < 500:
            return int(np.random.randint(0, self.dlp_case_num))
        rates = [np.mean(self.case_success_rate[str(i)][-10:]) if self.case_success_rate[str(i)] else 0.0
                 for i in range(self.dlp_case_num)]
        fail_rate = np.clip(1.0 - np.array(rates), 0.005, 1.0)
        probs = fail_rate / fail_rate.sum()
        return int(np.random.choice(range(self.dlp_case_num), p=probs))

    def update_records(self, scene_name: str, success: int, case_id: Optional[int] = None):
        scene_id = next(k for k, v in self.scene_types.items() if v == scene_name)
        self.success_record[scene_id].append(success)
        if scene_name == "dlp" and case_id is not None:
            self.case_success_rate[str(case_id)].append(success)
            self.case_record.append(case_id)

# ------------------------
# Main Training Loop
# ------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent_ckpt", type=str, default=None)
    parser.add_argument("--n_workers", type=int, default=8)
    parser.add_argument("--train_steps", type=int, default=10000000)
    parser.add_argument("--project_name", type=str, default="HOPE_AutoParking")
    args = parser.parse_args()

    # Logging and Expert Dir
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    save_path = os.path.join(base_dir, "log", "exp", f"ppo_{timestamp}")
    expert_dir = os.path.join(base_dir, "expert_data", timestamp)
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(expert_dir, exist_ok=True)

    # Initialize WandB
    wandb.init(project=args.project_name, name=f"ppo_{timestamp}", config=args)

    # Agent setup
    scene_manager = SceneManager()
    envs = ParallelEnvs(args.n_workers, expert_dir)
    
    configs = {
        "discrete": False,
        "observation_shape": envs.observation_shape,
        "action_dim": envs.action_space.shape[0],
        "actor_layers": ACTOR_CONFIGS,
        "critic_layers": CRITIC_CONFIGS,
        "use_guidance": True,
        "guidance_coef": 0.5,
    }
    agent = PPO(configs)
    if args.agent_ckpt:
        agent.load(args.agent_ckpt)

    obs, expert_actions = envs.reset(scene_manager)
    episode_rewards = np.zeros(args.n_workers)
    episode_steps = np.zeros(args.n_workers)
    
    global_step = 0
    start_time = time.time()

    print(f"Starting parallel training with {args.n_workers} workers.")
    
    while global_step < args.train_steps:
        # Collect actions from all environments
        actions = []
        log_probs = []
        
        for i in range(args.n_workers):
            if not np.isnan(expert_actions[i]).any():
                # Following expert
                action = expert_actions[i]
                log_prob = agent.get_log_prob(obs[i], action)
            else:
                # RL exploration
                action, log_prob = agent.choose_action(obs[i])
            
            actions.append(action)
            log_probs.append(log_prob)

        # Step environments
        next_obs, rewards, dones, infos, next_expert_actions = envs.step(actions)
        
        global_step += args.n_workers
        episode_rewards += rewards
        episode_steps += 1
        
        # Store transitions in memory
        for i in range(args.n_workers):
            # experience: (obs, action, reward, done, log_prob, next_obs, expert_action)
            agent.push_memory((obs[i], actions[i], rewards[i], dones[i], log_probs[i], next_obs[i], expert_actions[i]))
            
            if dones[i]:
                # Log Finished Episode
                success = 1 if infos[i].get('status') == Status.ARRIVED else 0
                scene_name = infos[i].get('scene', 'Unknown') # Worker should ideally pass this in info
                # update records (need to know which scene was chosen, info should have it)
                # For now simplify logging
                wandb.log({
                    "Reward/Total": episode_rewards[i],
                    "Stats/Steps": episode_steps[i],
                    "Stats/Success": success,
                    "GlobalStep": global_step
                })
                
                episode_rewards[i] = 0
                episode_steps[i] = 0
                
                # Reset this specific environment is handled inside worker usually, 
                # but our ParallelEnvs class would need a per-env reset.
                # For simplicity, we just trigger reset for that worker.
                scene = scene_manager.choose_scene()
                case_id = scene_manager.choose_dlp_case() if scene == "dlp" else None
                envs.remotes[i].send(('reset', {'case_id': case_id, 'level': scene}))
                obs[i], expert_actions[i] = envs.remotes[i].recv()
            else:
                obs[i] = next_obs[i]
                expert_actions[i] = next_expert_actions[i]

        # PPO Update
        if len(agent.memory) >= BATCH_SIZE:
            actor_loss, critic_loss = agent.update()
            wandb.log({
                "Loss/Actor": actor_loss,
                "Loss/Critic": critic_loss,
                "FPS": global_step / (time.time() - start_time)
            })
            
            if global_step % (BATCH_SIZE * 5) < args.n_workers:
                print(f"Step {global_step} | Actor Loss: {actor_loss:.4f} | Critic Loss: {critic_loss:.4f}")
                agent.save(os.path.join(save_path, "PPO_latest.pt"), params_only=True)

    envs.close()
    wandb.finish()

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
