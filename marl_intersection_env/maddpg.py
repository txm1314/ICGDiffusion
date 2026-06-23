import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReplayBuffer:
    def __init__(self, capacity: int, n_agents: int, obs_dim: int, action_dim: int):
        self.capacity = int(capacity)
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.position = 0
        self.size = 0
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, actions, rewards, next_obs, done: bool) -> None:
        self.obs[self.position] = obs
        self.actions[self.position] = actions
        self.rewards[self.position] = rewards
        self.next_obs[self.position] = next_obs
        self.dones[self.position, 0] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[indices], device=device),
            torch.as_tensor(self.actions[indices], device=device),
            torch.as_tensor(self.rewards[indices], device=device),
            torch.as_tensor(self.next_obs[indices], device=device),
            torch.as_tensor(self.dones[indices], device=device),
        )


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, output_tanh: bool = False):
        super().__init__()
        self.output_tanh = output_tanh
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        x = self.net(x)
        if self.output_tanh:
            x = torch.tanh(x)
        return x


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.mul_(1.0 - tau)
        target_param.data.add_(tau * source_param.data)


@dataclass
class MADDPGConfig:
    gamma: float = 0.95
    tau: float = 0.01
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    hidden_dim: int = 256
    batch_size: int = 128
    buffer_size: int = 100_000
    exploration_noise: float = 0.2
    noise_decay: float = 0.9995
    min_noise: float = 0.03


class MADDPG:
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        action_low: Sequence[float],
        action_high: Sequence[float],
        config: MADDPGConfig,
        device: str = "cpu",
    ):
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.config = config
        self.device = torch.device(device)
        self.action_low = torch.as_tensor(action_low, dtype=torch.float32, device=self.device)
        self.action_high = torch.as_tensor(action_high, dtype=torch.float32, device=self.device)
        self.action_center = (self.action_high + self.action_low) / 2.0
        self.action_scale = (self.action_high - self.action_low) / 2.0
        self.noise_std = config.exploration_noise

        joint_obs_dim = self.n_agents * self.obs_dim
        joint_action_dim = self.n_agents * self.action_dim
        critic_input_dim = joint_obs_dim + joint_action_dim

        self.actors = nn.ModuleList([
            MLP(self.obs_dim, self.action_dim, config.hidden_dim, output_tanh=True)
            for _ in range(self.n_agents)
        ]).to(self.device)
        self.target_actors = nn.ModuleList([
            MLP(self.obs_dim, self.action_dim, config.hidden_dim, output_tanh=True)
            for _ in range(self.n_agents)
        ]).to(self.device)
        self.critics = nn.ModuleList([
            MLP(critic_input_dim, 1, config.hidden_dim)
            for _ in range(self.n_agents)
        ]).to(self.device)
        self.target_critics = nn.ModuleList([
            MLP(critic_input_dim, 1, config.hidden_dim)
            for _ in range(self.n_agents)
        ]).to(self.device)

        self.target_actors.load_state_dict(self.actors.state_dict())
        self.target_critics.load_state_dict(self.critics.state_dict())

        self.actor_optimizers = [torch.optim.Adam(actor.parameters(), lr=config.actor_lr) for actor in self.actors]
        self.critic_optimizers = [torch.optim.Adam(critic.parameters(), lr=config.critic_lr) for critic in self.critics]
        self.replay_buffer = ReplayBuffer(config.buffer_size, n_agents, obs_dim, action_dim)

    def select_actions(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions = []
        with torch.no_grad():
            for agent_index, actor in enumerate(self.actors):
                normalized_action = actor(obs_tensor[agent_index].unsqueeze(0)).squeeze(0)
                action = self._denormalize_action(normalized_action)
                if explore:
                    noise = torch.randn_like(action) * self.noise_std * self.action_scale
                    action = action + noise
                action = torch.max(torch.min(action, self.action_high), self.action_low)
                actions.append(action.cpu().numpy())
        return np.asarray(actions, dtype=np.float32)

    def update(self) -> Dict[str, float]:
        if self.replay_buffer.size < self.config.batch_size:
            return {}

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(self.config.batch_size, self.device)
        batch_size = obs.shape[0]
        flat_obs = obs.reshape(batch_size, -1)
        flat_actions = actions.reshape(batch_size, -1)
        flat_next_obs = next_obs.reshape(batch_size, -1)

        with torch.no_grad():
            target_actions = []
            for agent_index, target_actor in enumerate(self.target_actors):
                target_action = self._denormalize_action(target_actor(next_obs[:, agent_index, :]))
                target_actions.append(target_action)
            flat_target_actions = torch.cat(target_actions, dim=-1)
            target_critic_input = torch.cat([flat_next_obs, flat_target_actions], dim=-1)

        critic_losses: List[float] = []
        actor_losses: List[float] = []
        for agent_index in range(self.n_agents):
            with torch.no_grad():
                target_q = self.target_critics[agent_index](target_critic_input)
                y = rewards[:, agent_index:agent_index + 1] + self.config.gamma * (1.0 - dones) * target_q

            critic_input = torch.cat([flat_obs, flat_actions], dim=-1)
            q = self.critics[agent_index](critic_input)
            critic_loss = F.mse_loss(q, y)
            self.critic_optimizers[agent_index].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[agent_index].parameters(), 1.0)
            self.critic_optimizers[agent_index].step()
            critic_losses.append(float(critic_loss.detach().cpu()))

            current_actions = []
            for policy_index, actor in enumerate(self.actors):
                actor_action = self._denormalize_action(actor(obs[:, policy_index, :]))
                if policy_index != agent_index:
                    actor_action = actor_action.detach()
                current_actions.append(actor_action)
            actor_input = torch.cat([flat_obs, torch.cat(current_actions, dim=-1)], dim=-1)
            actor_loss = -self.critics[agent_index](actor_input).mean()
            self.actor_optimizers[agent_index].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[agent_index].parameters(), 1.0)
            self.actor_optimizers[agent_index].step()
            actor_losses.append(float(actor_loss.detach().cpu()))

            soft_update(self.target_actors[agent_index], self.actors[agent_index], self.config.tau)
            soft_update(self.target_critics[agent_index], self.critics[agent_index], self.config.tau)

        self.noise_std = max(self.config.min_noise, self.noise_std * self.config.noise_decay)
        return {
            "critic_loss": float(np.mean(critic_losses)),
            "actor_loss": float(np.mean(actor_losses)),
            "noise_std": float(self.noise_std),
        }

    def save(self, output_dir: str) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for index, actor in enumerate(self.actors):
            torch.save(actor.state_dict(), output / f"actor_{index}.pt")
        for index, critic in enumerate(self.critics):
            torch.save(critic.state_dict(), output / f"critic_{index}.pt")

    def _denormalize_action(self, normalized_action: torch.Tensor) -> torch.Tensor:
        return self.action_center + normalized_action * self.action_scale


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
