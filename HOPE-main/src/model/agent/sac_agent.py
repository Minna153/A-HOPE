from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

from model.agent_base import ConfigBase, AgentBase
from model.network import *
from model.replay_memory import ReplayMemory
from model.state_norm import StateNorm
from model.action_mask import ActionMask
from env.astar_github.car import Car

class SACCriticAdapter(nn.Module):
    def __init__(self, configs: dict, action_dim:int=2):
        super().__init__()
        self.configs = deepcopy(configs)
        self.configs['input_action_dim'] = action_dim
        self.configs['n_modal'] += 1
        self.net = MultiObsEmbedding(self.configs)

    def forward(self, state: dict, action: torch.Tensor) -> torch.Tensor:
        state_action = state
        state_action['action'] = action
        x = self.net(state_action)
        return x
    
    def load_img_encoder(self, path: str = None, device: str = None, require_grad: bool = False) -> None:
        self.net.load_img_encoder(path, device, require_grad)


class SACConfig(ConfigBase):
    def __init__(self, configs):
        super().__init__()

        # hyperparameters
        self.lr_actor = self.lr
        self.lr_critic = self.lr
        self.lr_alpha = self.lr
        self.tau = 0.005
        self.adam_epsilon = 1e-8
        self.dist_type = "gaussian"
        self.hidden_size = 256
        self.memory_size = 10240
        self.batch_size = 32
        # self.mini_batch_size = 32
        self.mini_epoch = 1
        self.initial_temperature = 0.01
        self.action_dim = 2
        self.target_entropy = -self.action_dim

        # Guidance / Imitation parameters
        self.use_guidance = True
        self.guidance_coef = 0.5  # Weight for imitation loss

        # tricks
        self.learn_temperature = True
        self.state_norm = True
        self.reward_norm = False
        self.reward_scaling = False

        self.merge_configs(configs)


class SACAgent(AgentBase):
    """
    SAC (Soft Actor-Critic) Agent for autonomous parking.
    Simplified to use Lidar and Geometric features.
    """
    def __init__(
        self, configs: dict, discrete: bool = False, verbose: bool = False,
        save_params: bool = False, load_params: bool = False
    ) -> None:
        super().__init__(SACConfig, configs, verbose, save_params, load_params)
        self.discrete = discrete
        self.action_filter = ActionMask()
        self.car = Car() # Baseline vehicle from car.py

        # Metrics for debugging
        self.actor_loss_list = []
        self.critic_loss_list = []

        self._init_network()
        self.memory = ReplayMemory(self.configs.memory_size, ["log_prob", "next_obs", "expert_action"])

        if self.configs.state_norm:
            self.state_normalize = StateNorm(self.configs.observation_shape)

    def _init_network(self):
        """Initializes actor, double critics, and temperature parameter."""
        # Actor
        self.actor_net = MultiObsEmbedding(self.configs.actor_layers).to(self.device)
        self.log_std = nn.Parameter(
            torch.zeros(1, self.configs.action_dim, device=self.device)
        )
        self.actor_optimizer = torch.optim.Adam(
            [{'params': self.actor_net.parameters()}, {'params': self.log_std}],
            lr=self.configs.lr_actor
        )

        # Critics
        self.critic_net1 = SACCriticAdapter(self.configs.critic_layers).to(self.device)
        self.critic_target_net1 = deepcopy(self.critic_net1)
        self.critic_optimizer1 = torch.optim.Adam(self.critic_net1.parameters(), lr=self.configs.lr_critic)

        self.critic_net2 = SACCriticAdapter(self.configs.critic_layers).to(self.device)
        self.critic_target_net2 = deepcopy(self.critic_net2)
        self.critic_optimizer2 = torch.optim.Adam(self.critic_net2.parameters(), lr=self.configs.lr_critic)

        # Alpha (Temperature)
        self.log_alpha = torch.tensor(np.log(self.configs.initial_temperature), requires_grad=True, device=self.device)
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.configs.lr_alpha)

        self.check_list = [
            ("configs", self.configs, 0),
            ("actor_net", self.actor_net, 1),
            ("actor_optimizer", self.actor_optimizer, 1),
            ("critic_net1", self.critic_net1, 1),
            ("critic_optimizer1", self.critic_optimizer1, 1),
            ("critic_target1", self.critic_target_net1, 1),
            ("critic_net2", self.critic_net2, 1),
            ("critic_optimizer2", self.critic_optimizer2, 1),
            ("critic_target2", self.critic_target_net2, 1),
            ("log_alpha", self.log_alpha, 0),
            ("log_alpha_optimizer", self.log_alpha_optimizer, 1),
            ("log_std", self.log_std, 0)
        ]

    def _get_policy_distribution(self, obs: dict) -> Normal:
        """Computes the action distribution for a given observation."""
        observation = deepcopy(obs)
        if self.configs.state_norm:
            observation = self.state_normalize.state_norm(observation)
        observation = self.obs2tensor(observation)
        
        policy_output = self.actor_net(observation)
        mean = torch.clamp(policy_output, -1, 1)
        std = torch.exp(self.log_std.expand_as(mean))
        return Normal(mean, std)

    def choose_action(self, obs: dict):
        """Chooses an action based on the policy."""
        with torch.no_grad():
            dist = self._get_policy_distribution(obs)
            action_mask = obs.get('action_mask')
            action, log_prob = self._process_sampled_action(dist, action_mask)
        return action, log_prob

    def _process_sampled_action(self, dist, action_mask=None):
        """Samples an action and processes it."""
        if action_mask is not None:
            mean, std = dist.mean, dist.stddev
            action_np = self.action_filter.choose_action(mean, std, action_mask)
            action = torch.FloatTensor(action_np).to(self.device)
        else:
            action = dist.sample()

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
    
    def _merge_state_action(self, state:dict, action:torch.tensor):
        state['action'] = action
        return state
    
    @property
    def alpha(self):
        return self.log_alpha.exp()
    
    def _get_action_and_log_prob(self, obs):
        action_policy = self.actor_net(obs)
        mean =  torch.clamp(action_policy,-1,1)
        log_std = self.log_std.expand_as(mean)
        std = torch.exp(log_std)
        action_dist = Normal(mean, std)
        action_batch = action_dist.rsample()
        
        action_batch = torch.clamp(action_batch, -1, 1)
        log_prob = action_dist.log_prob(action_batch)
        return action_batch, log_prob

    def update(self):
        """Updates the SAC agent's parameters using guidance if available."""
        for _ in range(self.configs.mini_epoch):
            batches = self.memory.sample(self.configs.batch_size)
            state_batch = self.obs2tensor(batches["state"])
            action_batch = torch.FloatTensor(batches["action"]).to(self.device).reshape(-1, 2)
            expert_action_batch = torch.FloatTensor(np.array(batches["expert_action"])).to(self.device).reshape(-1, 2)
            
            rewards = torch.FloatTensor(np.array(batches["reward"])).unsqueeze(1)
            reward_batch = self._reward_norm(rewards) if self.configs.reward_norm else rewards
            reward_batch = reward_batch.to(self.device)
            done_batch = torch.FloatTensor(batches["done"]).to(self.device).unsqueeze(1)
            next_state_batch = self.obs2tensor(batches["next_obs"])
            
            # --- Soft Q-learning ---
            with torch.no_grad():
                next_action_batch, next_log_prob = self._get_action_and_log_prob(next_state_batch)
                next_log_prob = next_log_prob.sum(-1, keepdim=True)
                q1_target = self.critic_target_net1(next_state_batch, next_action_batch)
                q2_target = self.critic_target_net2(next_state_batch, next_action_batch)
                q_target = reward_batch + (1 - done_batch) * self.configs.gamma * (
                    torch.min(q1_target, q2_target) - self.alpha.detach() * next_log_prob
                )

            current_q1 = self.critic_net1(state_batch, action_batch)
            current_q2 = self.critic_net2(state_batch, action_batch)
            q1_loss = F.mse_loss(current_q1, q_target.detach())
            q2_loss = F.mse_loss(current_q2, q_target.detach())

            # Update Critics
            self.critic_optimizer1.zero_grad()
            q1_loss.backward()
            self.critic_optimizer1.step()
            self.critic_optimizer2.zero_grad()
            q2_loss.backward()
            self.critic_optimizer2.step()

            # --- Policy Update ---
            for params in self.critic_net1.parameters(): params.requires_grad = False
            for params in self.critic_net2.parameters(): params.requires_grad = False

            policy_output = self.actor_net(state_batch)
            sampled_action, log_prob = self._get_action_and_log_prob_from_output(policy_output)
            log_prob = log_prob.sum(-1, keepdim=True)
            
            q1_value = self.critic_net1(state_batch, sampled_action)
            q2_value = self.critic_net2(state_batch, sampled_action)
            
            sac_loss = (self.alpha.detach() * log_prob - torch.min(q1_value, q2_value)).mean()
            
            # Guidance Loss for SAC
            mask = ~torch.isnan(expert_action_batch).any(dim=1)
            guidance_loss = torch.tensor(0.0).to(self.device)
            if mask.any() and self.configs.use_guidance:
                guidance_loss = F.mse_loss(policy_output[mask], expert_action_batch[mask])
            
            total_actor_loss = sac_loss + self.configs.guidance_coef * guidance_loss

            self.actor_optimizer.zero_grad()
            total_actor_loss.backward()
            self.actor_optimizer.step()

            for params in self.critic_net1.parameters(): params.requires_grad = True
            for params in self.critic_net2.parameters(): params.requires_grad = True

            # --- Temperature Update ---
            if self.configs.learn_temperature:
                alpha_loss = (self.alpha * (-log_prob - self.configs.target_entropy).detach()).mean()
                self.log_alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.log_alpha_optimizer.step()

            # Soft Update
            self._soft_update(self.critic_target_net1, self.critic_net1)
            self._soft_update(self.critic_target_net2, self.critic_net2)

        return total_actor_loss.item(), q1_loss.item()

    def _get_action_and_log_prob_from_output(self, policy_output):
        mean = torch.clamp(policy_output, -1, 1)
        std = torch.exp(self.log_std.expand_as(mean))
        dist = Normal(mean, std)
        action = dist.rsample()
        action = torch.clamp(action, -1, 1)
        log_prob = dist.log_prob(action)
        return action, log_prob

    def _get_action_and_log_prob(self, state_dict):
        """Helper to get action and its log prob for SAC update (reparameterization trick)."""
        policy_output = self.actor_net(state_dict)
        mean = torch.clamp(policy_output, -1, 1)
        std = torch.exp(self.log_std.expand_as(mean))
        dist = Normal(mean, std)
        action = dist.rsample()  # Reparameterization
        action = torch.clamp(action, -1, 1)
        log_prob = dist.log_prob(action)
        return action, log_prob

    def save(self, path: str):
        """Saves agent state."""
        checkpoint = {
            "actor_net": self.actor_net.state_dict(),
            "critic_net1": self.critic_net1.state_dict(),
            "critic_net2": self.critic_net2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer1": self.critic_optimizer1.state_dict(),
            "critic_optimizer2": self.critic_optimizer2.state_dict(),
            "log_alpha": self.log_alpha,
            "log_std": self.log_std,
            "configs": self.configs,
            "state_normalize": self.state_normalize if self.configs.state_norm else None
        }
        torch.save(checkpoint, path)

    def load(self, path: str):
        """Loads agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_net.load_state_dict(checkpoint["actor_net"])
        self.critic_net1.load_state_dict(checkpoint["critic_net1"])
        self.critic_net2.load_state_dict(checkpoint["critic_net2"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer1.load_state_dict(checkpoint["critic_optimizer1"])
        self.critic_optimizer2.load_state_dict(checkpoint["critic_optimizer2"])
        self.log_alpha.data.copy_(checkpoint["log_alpha"].data)
        self.log_std.data.copy_(checkpoint["log_std"].data)
        if self.configs.state_norm:
            self.state_normalize = checkpoint["state_normalize"]

    def load_img_encoder(self, *args, **kwargs):
        """Deprecated: No longer uses image encoder."""
        print("Warning: load_img_encoder is deprecated and does nothing.")
