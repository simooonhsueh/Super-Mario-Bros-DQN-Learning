"""
訓練 Super Mario Bros 使用 DQN 的主程式
N26144395 電機所碩一 薛伊傑
"""

import os
import sys
import numpy as np
import random
import torch
import torch.nn as nn
import cv2
import gym
from collections import deque
from gym.wrappers import FrameStack
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

# 引用你的模組
# from utils import preprocess_frame 
from reward import *
from model import CustomCNN
from DQN import DQN, ReplayMemory

# ========== 0. Logger 設定==========
class Logger(object):
    def __init__(self, filename='training_log_1-1_composite.txt'):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')  

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() # 確保即時寫入

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger()

# ========== 1. 定義 Helper Wrappers ==========

class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False
        info = {}
        for i in range(self._skip):
            obs, reward, d, t, info = self.env.step(action)
            total_reward += reward
            done = d or t
            truncated = t
            if done:
                break
        return obs, total_reward, done, truncated, info

class MarioWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        if isinstance(obs, tuple):
            obs = obs[0]
        processed_obs = self._process_frame(obs)
        return processed_obs, {} 

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4:
            obs, reward, done, info = result
            truncated = False
        else:
            obs, reward, done, truncated, info = result
            
        processed_obs = self._process_frame(obs)
        return processed_obs, reward, done, truncated, info

    def _process_frame(self, frame):
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

# ========== 2. 環境設置 ==========
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
if isinstance(env, gym.wrappers.TimeLimit):
    env = env.env

env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = MarioWrapper(env)
env = SkipFrame(env, skip=4)
env = FrameStack(env, num_stack=4)

print("Final env:", env)

# ========== 3. 參數設定 ==========
LR = 1e-4              
BATCH_SIZE = 256
GAMMA = 0.99
MEMORY_SIZE = int(5e5) 
EPSILON_START = 1.0       
EPSILON_END = 0.01        
EPSILON_DECAY = 0.9999975 
TARGET_UPDATE = 2000      
TOTAL_TIMESTEPS = int(6e6) 
VISUALIZE = False         
MAX_STAGNATION_STEPS = 80 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 4. DQN 初始化 ==========
obs_shape = (4, 84, 84) 
n_actions = len(SIMPLE_MOVEMENT)

dqn = DQN(
    model=CustomCNN, 
    state_dim=obs_shape,
    action_dim=n_actions,
    learning_rate=LR,
    gamma=GAMMA,
    epsilon=EPSILON_START, 
    target_update=TARGET_UPDATE,
    device=device
)

memory = ReplayMemory(MEMORY_SIZE)
os.makedirs("ckpt", exist_ok=True)
best_reward = -float('inf') 

# 計算平均分數的佇列 (保留最近 50 筆)
reward_history = deque(maxlen=50)

# ========== 5. 訓練迴圈 (以場次顯示 ) ====================
step = 0
episode_num = 0  # 場次計數器

print(f"Start Training... Total Steps Target: {TOTAL_TIMESTEPS}")

while step < TOTAL_TIMESTEPS:
    # 每一場遊戲開始
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)

    done = False
    prev_info = info.copy() if isinstance(info, dict) else {}
    if "x_pos" not in prev_info: 
        prev_info = {"x_pos": 0, "coins": 0, "life": 2}
        
    cumulative_reward = 0 
    stagnation_time = 0
    episode_num += 1 

    # 單場遊戲迴圈
    while not done:
        input_state = np.expand_dims(state, axis=0)
        action = dqn.take_action(input_state)

        next_state, reward, done, truncated, info = env.step(action)
        done = done or truncated

        next_state = np.array(next_state, dtype=np.float32)

        cumulative_reward += reward
        custom_reward = get_coin_reward(info, reward, prev_info)
        
        scaled_reward = custom_reward // 1 
        scaled_reward = np.sign(scaled_reward) * (np.sqrt(abs(scaled_reward) + 1) - 1) + 0.001 * scaled_reward

        if info.get("x_pos", 0) == prev_info.get("x_pos", 0):
            stagnation_time += 1
            if stagnation_time >= MAX_STAGNATION_STEPS:
                done = True
        else:
            stagnation_time = 0

        memory.push(state, action, scaled_reward, next_state, done)
        state = next_state

        # 訓練
        # 每4步訓練一次
        if len(memory) >= BATCH_SIZE and step % 4 == 0: 
            batch = memory.sample(BATCH_SIZE)
            state_dict = {
                'states': batch[0], 'actions': batch[1], 'rewards': batch[2],
                'next_states': batch[3], 'dones': batch[4],
            }
            dqn.train_per_step(state_dict)

        # 衰減探索率
        if dqn.epsilon > EPSILON_END:
            dqn.epsilon *= EPSILON_DECAY
            
        prev_info = info
        step += 1
        
        if step >= TOTAL_TIMESTEPS:
            break
            
        if VISUALIZE:
            env.render()

    # ================= 這一場遊戲結束 (Done) =================
    
    # 1. 更新平均分數
    reward_history.append(cumulative_reward)
    avg_reward = np.mean(reward_history)

    # 計算並顯示進度百分比
    progress = (step / TOTAL_TIMESTEPS) * 100
    
    # 2. 印出這一場的完整結果
    print("=" * 160)
    print(f"Episode: {episode_num} | Progress: {progress:.2f}% | Step: {step}/{TOTAL_TIMESTEPS} | Score: {cumulative_reward:.2f} |Average Reward(Last 50): {avg_reward:.2f} | Epsilon: {dqn.epsilon:.4f}")

    # 3. 存下最佳模型
    if cumulative_reward > best_reward:
        best_reward = cumulative_reward
        model_path = os.path.join("ckpt", f"step_{step}_reward_{int(best_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), model_path)
        print(f"★ NEW BEST! Saved: {model_path}")
        
    # 4. 3060分以上就存檔備份
    if cumulative_reward > 3060:
        save_path = os.path.join("ckpt", f"success_step_{step}_reward_{int(cumulative_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), save_path)
        
    # # 5. 定期備份 (每50萬步)
    # if step % 500000 < 500: 
    #      save_path = os.path.join("ckpt", "checkpoint_latest.pth")
    #      torch.save(dqn.q_net.state_dict(), save_path)

env.close()
print("Training Finished!")