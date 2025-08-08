import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np

from model import CNNActorCritic
from helper import preprocess_obs
from envs import MultiALEEnv
import config

# ---------- Training function ----------
def train_ppo(rom_path,
              num_envs=2,
              total_steps=200_000,
              n_steps=128,
              gamma=0.99,
              lam=0.95,
              ent_coef=0.01,
              vf_coef=0.5,
              max_grad_norm=0.5,
              lr=2.5e-4,
              clip_eps=0.2,
              epochs=4,
              minibatch_size=256,
              log_interval=10,
              save_path="ppo_mario2.pt"):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    from ale_py import ALEInterface
    ale_tmp = ALEInterface()
    ale_tmp.loadROM(rom_path)
    action_set = ale_tmp.getMinimalActionSet()
    n_actions = len(action_set)
    print("Action set size:", n_actions)

    envs = MultiALEEnv(rom_path, num_envs=num_envs, frame_size=84, frame_stack=4, frameskip=4)

    model = CNNActorCritic(in_channels=4, n_actions=n_actions).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=3e-4)

    obs, _ = envs.reset()
    obs = np.array(obs, dtype=np.float32)

    global_step = 0
    start_time = time.time()

    while global_step < total_steps:
        obs_buffer = []
        actions_buffer = []
        logp_buffer = []
        rewards_buffer = []
        dones_buffer = []
        values_buffer = []

        for step_idx in range(n_steps):
            obs_t = preprocess_obs(obs).to(device)  # move to GPU
            with torch.no_grad():
                logits, values = model(obs_t)
                probs = torch.softmax(logits, dim=1)
                dist = Categorical(probs)
                actions = dist.sample()
                logp = dist.log_prob(actions)

            actions_np = actions.cpu().numpy()  # actions must go back to CPU for env
            next_obs, rewards, terminateds, truncateds, infos = envs.step(actions_np.tolist())
            dones = np.logical_or(terminateds, truncateds)
            next_obs = np.array(next_obs)

            # Keep everything as GPU tensors here
            obs_buffer.append(torch.as_tensor(obs, dtype=torch.float32, device=device))
            actions_buffer.append(actions)
            logp_buffer.append(logp)
            rewards_buffer.append(torch.as_tensor(rewards, dtype=torch.float32, device=device))
            dones_buffer.append(torch.as_tensor(dones, dtype=torch.float32, device=device))
            values_buffer.append(values)

            obs = next_obs
            global_step += num_envs

        obs_t = preprocess_obs(obs).to(device)
        with torch.no_grad():
            _, next_values = model(obs_t)

        # Stack tensors on GPU
        obs_arr = torch.stack(obs_buffer)           # (T, N, H, W, C) float
        actions_arr = torch.stack(actions_buffer)   # (T, N)
        logp_arr = torch.stack(logp_buffer)         # (T, N)
        rewards_arr = torch.stack(rewards_buffer)   # (T, N)
        dones_arr = torch.stack(dones_buffer)       # (T, N)
        values_arr = torch.stack(values_buffer)     # (T, N)

        # Compute GAE on GPU
        advantages = torch.zeros_like(rewards_arr, device=device)
        last_gae = 0
        for t in reversed(range(n_steps)):
            mask = 1.0 - dones_arr[t]
            delta = rewards_arr[t] + gamma * next_values * mask - values_arr[t]
            advantages[t] = last_gae = delta + gamma * lam * mask * last_gae
            next_values = values_arr[t]

        returns = advantages + values_arr

        # Flatten
        b_obs_t = obs_arr.view(-1, *obs_arr.shape[2:]).permute(0, 3, 1, 2) / 255.0
        b_actions_t = actions_arr.view(-1)
        b_logp_old_t = logp_arr.view(-1)
        b_returns_t = returns.view(-1)
        b_adv_t = advantages.view(-1)

        # Normalize advantages
        b_adv_t = (b_adv_t - b_adv_t.mean()) / (b_adv_t.std() + 1e-8)

        batch_size = b_obs_t.size(0)
        inds = np.arange(batch_size)

        for epoch in range(epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start:start+minibatch_size]
                mb_obs = b_obs_t[mb_inds]
                mb_actions = b_actions_t[mb_inds]
                mb_old_logp = b_logp_old_t[mb_inds]
                mb_returns = b_returns_t[mb_inds]
                mb_adv = b_adv_t[mb_inds]

                logits, values = model(mb_obs)
                probs = torch.softmax(logits, dim=1)
                dist = Categorical(probs)
                mb_logp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                ratio = torch.exp(mb_logp - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (mb_returns - values).pow(2).mean()

                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if (global_step // (n_steps * num_envs)) % log_interval == 0:
            elapsed = time.time() - start_time
            fps = int(global_step / elapsed)
            avg_return = rewards_arr.sum(dim=0).mean().item()
            print(f"Step {global_step}/{total_steps} | fps {fps} | avg rollout sum {avg_return:.3f}")

        if global_step % config.CHECKPOINT_STEPS == 0:
            torch.save(model.state_dict(), save_path)
            print(f"Saved model to {save_path}")

    envs.close()
    torch.save(model.state_dict(), save_path)
    print("Training finished, model saved to", save_path)



# === Run training ===
rom_path = "assault.bin"
train_ppo(
    rom_path=config.ROM_PATH, 
    num_envs=config.NUM_ENVS, 
    total_steps=config.TOTAL_STEPs, 
    n_steps=config.N_STEPS, 
    minibatch_size=128, 
    epochs=config.EPOCHS,
    lr=config.LR,
    gamma=config.GAMMA,
    lam=config.LAM,
    ent_coef=config.ENT_COEF,
    vf_coef=config.VF_COEF,
    clip_eps=config.VF_COEF,
    max_grad_norm=config.MAX_GRAD_NORM, 
    log_interval=config.LOG_INTERVAL,
    save_path=config.SAVE_PATH)