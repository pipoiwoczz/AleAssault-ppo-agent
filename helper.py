import numpy as np
import torch

# Preprocess observation to (stack, frame, frame)
def preprocess_obs(obs_batch):
    # obs_batch: (B, H, W, C) uint8 -> return (B, C, H, W) float32 normalized [0,1]
    if isinstance(obs_batch, list):
        obs_batch = np.stack(obs_batch, axis=0)
    obs_t = torch.from_numpy(obs_batch).permute(0,3,1,2).float() / 255.0
    return obs_t

# GAE returns
def compute_gae(rewards, dones, values, last_value, gamma, lam):
    # rewards: (T, N)
    # dones: (T, N)
    # values: (T, N)
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * (last_value * mask) - values[t]
        advantages[t] = last_gae = delta + gamma * lam * mask * last_gae
        last_value = values[t]
    returns = advantages + values
    return advantages, returns