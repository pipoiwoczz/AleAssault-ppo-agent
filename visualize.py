import torch
import gymnasium as gym
from ale_py import ALEInterface
import time

from envs import AtariPreprocessing
from model import CNNActorCritic
import config


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ale = ALEInterface()
ale.loadROM(config.ROM_PATH)

# Recreate Model 
action_dim = 7  # assault action space
obs_shape = (4, 84, 84)  # standard ALE obs
model = CNNActorCritic(in_channels=4, n_actions=7).to(device)

# Load Weights 
state_dict = torch.load(config.LOAD_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()

# Create Eval Environment 
env = gym.make("ALE/Assault", render_mode="human", frameskip=4, full_action_space=True)
env = AtariPreprocessing(env, frame_size=84, frame_stack=4)

# ===== Visualization Loop =====
obs, info = env.reset()
total_reward = 0

# Visualize with 512 step
step = 0
while step < 512:
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1,84,84,4)
    obs_t = obs_t.permute(0, 3, 1, 2) / 255.0  # -> (1,4,84,84)

    with torch.no_grad():
        logits, _ = model(obs_t)  # forward pass
        action = env.action_space.sample()
        # print(f"Action {step}: {action}")

    obs, reward, done, truncated, info = env.step(action.item())
    total_reward += reward

    step += 1
    # print("Step: ", step)
    time.sleep(0.2)

    if done or truncated:
        print(f"Episode finished. Total reward: {total_reward}")
        obs, info = env.reset()
    

# Print avg reward(score) per step
print("Total Score: ", total_reward)
print("Avg score (per_step): ", total_reward / step)
