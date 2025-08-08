import gymnasium as gym
import numpy as np
import cv2
from collections import deque
from gymnasium.vector import SyncVectorEnv
from ale_py import ALEInterface

class MultiALEEnv:
    def __init__(self, rom_path, num_envs=2, frame_size=84, frame_stack=4, frameskip=4):
        self.num_envs = num_envs
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.frameskip = frameskip
        self.ale = ALEInterface()
        self.ale.loadROM(rom_path)

        def make_env():
            env = gym.make("ALE/Assault", render_mode=None, frameskip=self.frameskip, full_action_space=True,  repeat_action_probability=0.0)
            env = AtariPreprocessing(env, frame_size=self.frame_size, frame_stack=self.frame_stack)
            return env

        self.envs = SyncVectorEnv([make_env for _ in range(self.num_envs)])

    def reset(self):
        obs, info = self.envs.reset()
        return obs, info

    def step(self, actions):
        obs, rewards, dones, truncs, infos = self.envs.step(actions)
        return obs, rewards, dones, truncs, infos

    def close(self):
        self.envs.close()


class AtariPreprocessing(gym.Wrapper):
    def __init__(self, env, frame_size=84, frame_stack=4):
        super().__init__(env)
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.frames = deque(maxlen=frame_stack)
        self.last_x = None

        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(frame_size, frame_size, frame_stack),
            dtype=np.uint8
        )

    def preprocess(self, obs):
        obs_gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        obs_resized = cv2.resize(obs_gray, (self.frame_size, self.frame_size), interpolation=cv2.INTER_AREA)
        return obs_resized

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # self.last_x = info['x_pos']
        obs = self.preprocess(obs)
        for _ in range(self.frame_stack):
            self.frames.append(obs)
        return np.stack(self.frames, axis=-1), info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        # if (info['x_pos'] - self.last_x) == 0:
        #     reward -= 1
        # self.last_x = info['x_pos']
        obs = self.preprocess(obs)
        self.frames.append(obs)
        return np.stack(self.frames, axis=-1), reward, done, truncated, info



# TEST ENVS
# rom_path = "assault.bin"  
# env = MultiALEEnv(rom_path, num_envs=2)

# obs, info = env.reset()
# print("Info: ", info)
# print("Obs shape:", obs.shape)  # (2, 84, 84, 4)

# actions = [env.envs.single_action_space.sample() for _ in range(2)]
# obs, rewards, dones, truncs, infos = env.step(actions)
# print("Step obs shape:", obs.shape)

# env.close()