import torch
import gymnasium as gym
import numpy as np
import cv2
from collections import deque
import torch.nn as nn
from ale_py import ALEInterface
import time

from envs import AtariPreprocessing
from model import CNNActorCritic
import config

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ale = ALEInterface()
ale.loadROM(config.ROM_PATH)

# Env
env = gym.make("ALE/Assault", frameskip=4, full_action_space=True)
env = AtariPreprocessing(env, frame_size=84, frame_stack=4)


# Load Weights 
action_dim = 7  # assault action space
obs_shape = (4, 84, 84)  # standard ALE obs
model = CNNActorCritic(in_channels=4, n_actions=7).to(device)
state_dict = torch.load(config.LOAD_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# ===== Visualization Loop =====
obs, info = env.reset()
total_reward = 0

# Evalute with 512 step 10 times
for i in range(10):
    step = 0
    obs, info = env.reset()

    while step < 512:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1,84,84,4)
        obs_t = obs_t.permute(0, 3, 1, 2) / 255.0  # -> (1,4,84,84)

        with torch.no_grad():
            logits, _ = model(obs_t)  # forward pass
            action = env.action_space.sample()

        obs, reward, done, truncated, info = env.step(action.item())
        total_reward += reward

        step += 1
            
# Print evaluation
print("=================  EVALUATION  ===================")
print("Total reward: ", total_reward)
print("Average reward: ", total_reward / 10)