from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal, Beta
import numpy as np

from model.agent_base import ConfigBase, AgentBase
from model.network import *
from model.replay_memory import ReplayMemory
from model.state_norm import StateNorm
from model.action_mask import ActionMask
from env.astar_github.car import Car

class PPOConfig(ConfigBase):
    def __init__(self, configs):
        super().__init__()

        # hyperparameters
        self.lr_actor = self.lr
        self.lr_critic = self.lr*5
        self.adam_epsilon = 1e-8
        self.dist_type = "gaussian"
        self.hidden_size = 256
        self.mini_epoch = 10
        self.mini_batch = 32

        self.clip_epsilon = 0.2
        self.lambda_ = 0.95
        self.var_max = 1
        
        # Guidance / Imitation parameters
        self.use_guidance = True
        self.guidance_coef = 0.5  # Weight for imitation loss

        # tricks
        self.adv_norm = True
        self.state_norm = True
        self.reward_norm = False
        self.use_gae = True
        self.reward_scaling = False
        self.gradient_clip = False
        self.policy_entropy = False
        self.entropy_coef = 0.01

        self.merge_configs(configs)


class PPOAgent(AgentBase):
    """
    PPO (Proximal Policy Optimization) Agent for autonomous parking.
    Optimized to handle Lidar and Geometric features without BEV image.
    """
    def __init__(
        self, configs: dict, discrete: bool = False, verbose: bool = False,
        save_params: bool = False, load_params: bool = False
    ) -> None:
        super().__init__(PPOConfig, configs, verbose, save_params, load_params)
        self.discrete = discrete
        self.action_filter = ActionMask()
        self.car = Car() # Baseline vehicle from car.py

        # Metrics for debugging
        self.actor_loss_list = []
        self.critic_loss_list = []

        self._init_network()
        self.memory = ReplayMemory(self.configs.batch_size, ["log_prob", "next_obs", "expert_action"])

        if self.configs.state_norm:
            self.state_normalize = StateNorm(self.configs.observation_shape)

    def _init_network(self):
        """Initializes actor and critic networks and their optimizers."""
        self.actor_net = MultiObsEmbedding(self.configs.actor_layers).to(self.device)
        
        if self.configs.dist_type == "gaussian":
            self.log_std = nn.Parameter(
                torch.zeros(1, self.configs.action_dim, device=self.device)
            )
            self.actor_optimizer = torch.optim.Adam(
                [{'params': self.actor_net.parameters()}, {'params': self.log_std}],
                lr=self.configs.lr_actor,
                eps=self.configs.adam_epsilon
            )
        else:
            self.actor_optimizer = torch.optim.Adam(
                self.actor_net.parameters(),
                lr=self.configs.lr_actor,
                eps=self.configs.adam_epsilon
            )

        self.critic_net = MultiObsEmbedding(self.configs.critic_layers).to(self.device)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_net.parameters(),
            lr=self.configs.lr_critic,
            eps=self.configs.adam_epsilon
        )
        self.critic_target = deepcopy(self.critic_net).to(self.device)
        
        self.check_list = [
            ("configs", self.configs, 0),
            ("actor_net", self.actor_net, 1),
            ("actor_optimizer", self.actor_optimizer, 1),
            ("critic_net", self.critic_net, 1),
            ("critic_optimizer", self.critic_optimizer, 1),
            ("critic_target", self.critic_target, 1)
        ]
        if self.configs.dist_type == "gaussian":
            self.check_list.append(("log_std", self.log_std, 0))

    def _get_policy_distribution(self, obs: dict) -> torch.distributions.Distribution:
        """Computes the action distribution for a given observation."""
        observation = deepcopy(obs)
        if self.configs.state_norm:
            observation = self.state_normalize.state_norm(observation)
        observation = self.obs2tensor(observation)
        
        policy_output = self.actor_net(observation)
        
        if self.discrete:
            return Categorical(F.softmax(policy_output, dim=-1))
        
        if self.configs.dist_type == "beta":
            alpha, beta = torch.chunk(policy_output, 2, dim=-1)
            alpha = F.softplus(alpha) + 1.0
            beta = F.softplus(beta) + 1.0
            return Beta(alpha, beta)
            
        if self.configs.dist_type == "gaussian":
            mean = torch.clamp(policy_output, -1, 1)
            std = torch.exp(self.log_std.expand_as(mean))
            return Normal(mean, std)
            
        raise ValueError(f"Unsupported distribution type: {self.configs.dist_type}")

    def choose_action(self, obs: dict):
        """Chooses an action based on the policy and observation."""
        with torch.no_grad():
            dist = self._get_policy_distribution(obs)
            action_mask = obs.get('action_mask')
            action, log_prob = self._process_sampled_action(dist, action_mask)
        return action, log_prob

    def _process_sampled_action(self, dist, action_mask=None):
        """Samples an action and computes its log probability."""
        if action_mask is not None:
            mean, std = dist.mean, dist.stddev
            action_np = self.action_filter.choose_action(mean, std, action_mask)
            action = torch.FloatTensor(action_np).to(self.device)
        else:
            action = dist.sample()

        if not self.discrete and self.configs.dist_type == "gaussian":
            action = torch.clamp(action, -1, 1)
            
        log_prob = dist.log_prob(action)
        return action.detach().cpu().numpy().flatten(), log_prob.detach().cpu().numpy().flatten()

    def get_action(self, obs: dict):
        """Standard interface for getting an action."""
        return self.choose_action(obs)

    def get_log_prob(self, obs: dict, action: np.ndarray):
        """Computes log probability for a specific action."""
        dist = self._get_policy_distribution(obs)
        action_tensor = torch.FloatTensor(action).to(self.device)
        log_prob = dist.log_prob(action_tensor)
        return log_prob.detach().cpu().numpy().flatten()

    def step(self, distance, steer):
        """Physical update using car.py baseline."""
        return self.car.step(distance, steer)

    def push_memory(self, observations):
        """
        Stores experience in the buffer.
        Args:
            observations(tuple): (obs, action, reward, done, log_prob, next_obs, expert_action)
        """
        # Unpack observations, including expert_action for guidance
        obs, action, reward, done, log_prob, next_obs, expert_action = deepcopy(observations)
        
        if self.configs.state_norm:
            obs = self.state_normalize.state_norm(obs)
            next_obs = self.state_normalize.state_norm(next_obs, update=True)
            
        stored_obs = (obs, action, reward, done, log_prob, next_obs, expert_action)
        self.memory.push(stored_obs)

    def _reward_norm(self, reward):
        return (reward - reward.mean()) / (reward.std() + 1e-8)

    def obs2tensor(self, obs):
        if isinstance(obs, list):
            merged_obs = {}
            for obs_type in self.configs.observation_shape.keys():
                merged_obs[obs_type] = []
                for o in obs:
                    merged_obs[obs_type].append(o[obs_type])
                merged_obs[obs_type] = torch.FloatTensor(np.array(merged_obs[obs_type])).to(self.device)
            obs = merged_obs 
        elif isinstance(obs, dict):
            for obs_type in self.configs.observation_shape.keys():
                obs[obs_type] = torch.FloatTensor(obs[obs_type]).to(self.device).unsqueeze(0)
        else:
            raise NotImplementedError()
        return obs
    
    def get_obs(self, obs, ids):
        return {k:obs[k][ids] for k in obs }

    def update(self):
        """Updates the agent's parameters using the collected experiences and Hybrid A* guidance."""
        if len(self.memory) < self.configs.batch_size:
            return 0, 0

        batches = self.memory.get_items(np.arange(len(self.memory)))
        state_batch = self.obs2tensor(batches["state"])
        
        # Ensure expert_action is a numpy array before converting to tensor
        expert_actions = np.array(batches["expert_action"])
        expert_action_batch = torch.FloatTensor(expert_actions).to(self.device).reshape(-1, self.configs.action_dim)
        
        if self.discrete:
            action_batch = torch.IntTensor(batches["action"]).to(self.device)
        else:
            action_batch = torch.FloatTensor(np.array(batches["action"])).to(self.device)
            
        rewards = torch.FloatTensor(np.array(batches["reward"])).unsqueeze(1)
        reward_batch = self._reward_norm(rewards) if self.configs.reward_norm else rewards
        reward_batch = reward_batch.to(self.device)
        
        done_batch = torch.FloatTensor(np.array(batches["done"])).to(self.device).unsqueeze(1)
        old_log_prob_batch = torch.FloatTensor(np.array(batches["log_prob"])).to(self.device)
        next_state_batch = self.obs2tensor(batches["next_obs"])
        self.memory.clear()

        # Compute Advantages using GAE or standard deltas
        with torch.no_grad():
            value = self.critic_net(state_batch)
            next_value = self.critic_net(next_state_batch)
            deltas = reward_batch + self.configs.gamma * (1 - done_batch) * next_value - value
            
            if self.configs.use_gae:
                gae = 0
                adv = []
                for delta, done in zip(reversed(deltas.cpu().flatten().numpy()), 
                                       reversed(done_batch.cpu().flatten().numpy())):
                    gae = delta + self.configs.gamma * self.configs.lambda_ * gae * (1.0 - done)
                    adv.append(gae)
                adv.reverse()
                adv = torch.FloatTensor(adv).view(-1, 1).to(self.device)
            else:
                adv = deltas
                
            v_target = adv + value # Return to target value
            if self.configs.adv_norm:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        
        # PPO Update
        batch_size = len(action_batch)
        for _ in range(self.configs.mini_epoch):
            indices = np.arange(batch_size)
            np.random.shuffle(indices)
            
            for start in range(0, batch_size, self.configs.mini_batch):
                end = min(start + self.configs.mini_batch, batch_size)
                ri = indices[start:end]
                
                state = self.get_obs(state_batch, ri)
                current_v = self.critic_net(state)
                
                # Distribution-specific log_prob and entropy
                policy_output = self.actor_net(state)
                dist = self._get_dist_from_output(policy_output)
                
                dist_entropy = dist.entropy().sum(1, keepdim=True)
                log_prob = dist.log_prob(action_batch[ri])
                
                if not self.discrete:
                    log_prob = torch.sum(log_prob, dim=1, keepdim=True)
                    old_log_prob = torch.sum(old_log_prob_batch[ri], dim=1, keepdim=True)
                else:
                    log_prob = log_prob.view(-1, 1)
                    old_log_prob = old_log_prob_batch[ri].view(-1, 1)

                prob_ratio = (log_prob - old_log_prob).exp()
                
                # PPO Loss
                surr1 = prob_ratio * adv[ri]
                surr2 = torch.clamp(prob_ratio, 1 - self.configs.clip_epsilon, 1 + self.configs.clip_epsilon) * adv[ri]
                ppo_loss = -torch.min(surr1, surr2).mean()
                
                # Guidance Loss (Behavioral Cloning / Imitation)
                # Only if expert_action is valid (not None or NaN)
                mask = ~torch.isnan(expert_action_batch[ri]).any(dim=1)
                guidance_loss = torch.tensor(0.0).to(self.device)
                if mask.any() and self.configs.use_guidance:
                    guidance_loss = F.mse_loss(policy_output[mask], expert_action_batch[ri][mask])
                
                total_actor_loss = ppo_loss + self.configs.guidance_coef * guidance_loss
                
                if self.configs.policy_entropy:
                    total_actor_loss += -self.configs.entropy_coef * dist_entropy.mean()
                
                critic_loss = F.mse_loss(v_target[ri], current_v)

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_actor_loss.backward()
                critic_loss.backward()
                
                if self.configs.gradient_clip:
                    nn.utils.clip_grad_norm_(self.actor_net.parameters(), 0.5)
                    nn.utils.clip_grad_norm_(self.critic_net.parameters(), 0.5)
                    
                self.actor_optimizer.step()
                self.critic_optimizer.step()

                self.actor_loss_list.append(total_actor_loss.item())
                self.critic_loss_list.append(critic_loss.item())

            self._soft_update(self.critic_target, self.critic_net)

        return np.mean(self.actor_loss_list[-10:]), np.mean(self.critic_loss_list[-10:])

    def _get_dist_from_output(self, policy_output):
        if self.discrete:
            return Categorical(F.softmax(policy_output, dim=-1))
        if self.configs.dist_type == "beta":
            alpha, beta = torch.chunk(policy_output, 2, dim=-1)
            alpha = F.softplus(alpha) + 1.0
            beta = F.softplus(beta) + 1.0
            return Beta(alpha, beta)
        if self.configs.dist_type == "gaussian":
            mean = torch.clamp(policy_output, -1, 1)
            std = torch.exp(self.log_std.expand_as(mean))
            return Normal(mean, std)
        raise ValueError("Unsupported distribution type")

    def save(self, path: str, params_only: bool = True):
        """Saves agent state."""
        checkpoint = {
            "actor_net": self.actor_net.state_dict(),
            "critic_net": self.critic_net.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "state_normalize": self.state_normalize if self.configs.state_norm else None,
            "configs": self.configs
        }
        if self.configs.dist_type == "gaussian":
            checkpoint["log_std"] = self.log_std
        torch.save(checkpoint, path)

    def load(self, path: str):
        """Loads agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_net.load_state_dict(checkpoint["actor_net"])
        self.critic_net.load_state_dict(checkpoint["critic_net"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        if self.configs.state_norm:
            self.state_normalize = checkpoint["state_normalize"]
        if self.configs.dist_type == "gaussian" and "log_std" in checkpoint:
            self.log_std.data.copy_(checkpoint["log_std"].data)
