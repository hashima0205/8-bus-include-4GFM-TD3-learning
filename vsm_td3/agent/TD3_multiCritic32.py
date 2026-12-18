# -*- coding: utf-8 -*-
"""
  Implementation of TD3 agent using pytorch
  w/ Modification of multiple critic for multiple rewards
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########################################################################
# Neural Networks (actor and critic)
########################################################################
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()

        self.l1 = nn.Linear(state_dim, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 1)
        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, 32)
        self.l5 = nn.Linear(32, 32)
        self.l6 = nn.Linear(32, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        # Q1 forward
        q1 = torch.tanh(self.l1(sa))
        q1 = torch.tanh(self.l2(q1))
        q1 = torch.sigmoid(self.l3(q1))
        # Q2 forward
        q2 = torch.tanh(self.l4(sa))
        q2 = torch.tanh(self.l5(q2))
        q2 = torch.sigmoid(self.l6(q2))
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = torch.tanh(self.l1(sa))
        q1 = torch.tanh(self.l2(q1))
        q1 = torch.sigmoid(self.l3(q1))
        return q1

class MultiCritic(nn.Module):
    """ One critic for each reward signal"""
    def __init__(self, state_dim, action_dim, n_rewards):
        super().__init__()
        self.blocks = nn.ModuleList([Critic(state_dim, action_dim) for _ in range(n_rewards)])
        self.n_rewards = n_rewards

    def forward(self, state, action):
        # list of (Q1, Q2)
        out = [blk(state, action) for blk in self.blocks]
        # それぞれを結合（B×n, 1）形に
        q1 = torch.cat([o[0] for o in out], dim=1)  # shape: [B, n_rewards]
        q2 = torch.cat([o[1] for o in out], dim=1)  # shape: [B, n_rewards]
        return q1, q2

    def Q1_all(self, state, action):
        q1_list = [blk.Q1(state, action) for blk in self.blocks]
        return torch.cat(q1_list, dim=1)  # [B, n_rewards]


###########################################################################
# Reply buffer
###########################################################################
class ReplayMemory(object):
    def __init__(self, state_dim, action_dim, max_size, n_rewards):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        # buffers
        self.state      = np.zeros((max_size, state_dim))
        self.action     = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward     = np.zeros((max_size, n_rewards))
        self.not_done   = np.zeros((max_size, 1))

    def add(self, state, action, next_state, reward, done):
        # buffering
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        # move pointer
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.not_done[ind]).to(device)
            )

    def __len__(self):
        return self.size

###########################################################################
# PIRL agent
###########################################################################

class Agent(object):
    def __init__(self, state_dim, action_dim, max_action, n_rewards,
                 ## TD3 Options
                 ACTOR_LEARN_RATE   = 3e-4,
                 CRITIC_LEARN_RATE  = 3e-4,
         		 DISCOUNT           = 0.99,
                 REPLAY_MEMORY_SIZE = 5000,
                 REPLAY_MEMORY_MIN  = 100,
                 MINIBATCH_SIZE     = 32,
                 EXPL_NOLISE        = 0.1,      # Std of Gaussian exploration noise

                 TAU                = 0.005,
                 POLICY_NOISE       = 0.2,
                 NOISE_CLIP         = 0.5,
                 POLICY_FREQ        = 2,

                 ):

        # Neural Networks (Actor and Critic)
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LEARN_RATE)
        self.critic = MultiCritic(state_dim, action_dim, n_rewards).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=CRITIC_LEARN_RATE)

        # Replay Memory
        self.replay_memory = ReplayMemory(state_dim, action_dim, REPLAY_MEMORY_SIZE, n_rewards=n_rewards)
        self.REPLAY_MEMORY_MIN = REPLAY_MEMORY_MIN
        self.MINIBATCH_SIZE    = MINIBATCH_SIZE

        # TD3 Options
        self.action_dim   = action_dim
        self.max_action   = max_action
        self.discount     = DISCOUNT
        self.EXPL_NOISE   = EXPL_NOLISE
        self.tau          = TAU
        self.policy_noise = POLICY_NOISE
        self.noise_clip   = NOISE_CLIP
        self.policy_freq  = POLICY_FREQ


        # Initialization
        self.policy_update_cnt = 0

    def get_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def get_value(self, state):
        state  = torch.FloatTensor(state.reshape(1, -1)).to(device)
        action = self.actor(state)
        return self.critic.Q1_all(state, action).cpu().data.numpy().flatten()


    ####################################################################
    # Training loop
    ####################################################################
    def update_step(self):

        ###############################################
        # Calculate TD3 Critic loss
        ###############################################
        # Sample replay buffer
        state, action, next_state, reward, not_done = self.replay_memory.sample(self.MINIBATCH_SIZE)

        # Calculate target
        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (
                torch.randn_like(action) * self.policy_noise
                ).clamp(-self.noise_clip, self.noise_clip)

            next_action = (
                self.actor_target(next_state) + noise
                ).clamp(-self.max_action, self.max_action)

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.discount * target_Q

        # Compute critic loss
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        #####################################
        # Update neural network weights
        #####################################
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        ###############################################
        # Delayed policy updates
        ###############################################
        self.policy_update_cnt = (self.policy_update_cnt + 1) % self.policy_freq
        if self.policy_update_cnt == 0:

            # Aggregate critics
            q1_all = self.critic.Q1_all(state, self.actor(state))
            q_agg  = torch.min(q1_all, dim=1, keepdim=True).values #複数のCriticの最小をとる

            # Compute actor losse
            actor_loss = -q_agg.mean()

            # Optimize the actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update the frozen target models
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    ########################################################
