"""
訓練 Super Mario Bros 使用 DQN - 複合獎勵版 (7-in-1)
"""

import os
import sys
import numpy as np
import random
import torch
import torch.nn as nn
import cv2
import gym
import time              
import datetime          
from collections import deque
from gym.wrappers import FrameStack
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from reward import get_composite_reward # 使用複合獎勵
from model import CustomCNN
from DQN import DQN, ReplayMemory

# ========== 0. Logger 設定 (將輸出同時寫入檔案) ==========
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

# 將系統輸出重定向到 Logger
sys.stdout = Logger()

# ========== 1. 定義 Helper Wrappers ========================================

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

# ========== 2. 環境設置 ========================================
env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
if isinstance(env, gym.wrappers.TimeLimit):
    env = env.env

env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = MarioWrapper(env)
env = SkipFrame(env, skip=4)
env = FrameStack(env, num_stack=4)

print("Final env:", env)

# ========== 3. 參數設定 ========================================
LR = 1e-4               
BATCH_SIZE = 256
GAMMA = 0.99
MEMORY_SIZE = int(5e5) 
EPSILON_START = 1.0        
EPSILON_END = 0.01        
EPSILON_DECAY = 0.9999975 
TARGET_UPDATE = 2000       
TOTAL_TIMESTEPS = int(5e6) 
VISUALIZE = True         
MAX_STAGNATION_STEPS = 80 
CKPT_DIR = "ckpt_composite_reward" # 複合獎勵專用存檔區

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 4. DQN 初始化 ========================================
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
os.makedirs(CKPT_DIR, exist_ok=True)
best_reward = -float('inf') 

# 計算平均分數的佇列 (保留最近 50 筆)
reward_history = deque(maxlen=50)

# ========== 5. 訓練迴圈 (以場次顯示 ) ====================
step = 0
episode_num = 0  # 場次計數器

print(f"Start Training with Composite Reward... Total Steps Target: {TOTAL_TIMESTEPS}")
start_time = time.time()  # 開始計時

while step < TOTAL_TIMESTEPS:
    # 每一場遊戲開始
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)

    done = False
    prev_info = info.copy() if isinstance(info, dict) else {}
    if "x_pos" not in prev_info: 
        prev_info = {"x_pos": 0, "coins": 0, "life": 2, "score": 0, "y_pos": 79}
        
    cumulative_reward = 0 
    cumulative_custom_reward = 0 # 紀錄複合獎勵總分
    stagnation_time = 0
    episode_num += 1 

    # 單場遊戲迴圈
    while not done:
        input_state = np.expand_dims(state, axis=0)
        action = dqn.take_action(input_state)

        next_state, reward, done, truncated, info = env.step(action)
        done = done or truncated

        next_state = np.array(next_state, dtype=np.float32)

        # ★★★ 呼叫複合獎勵 (7種合1) ★★★
        custom_reward = get_composite_reward(info, reward, prev_info, done)
        
        cumulative_reward += reward # 原始 Gym 分數
        cumulative_custom_reward += custom_reward # 特製的分數
        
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
    
    # ============================================================
    # 2.計算時間與 ETA
    current_time = time.time()
    elapsed_seconds = current_time - start_time  # 經過秒數
    
    # 計算 ETA (預計剩餘時間)
    if elapsed_seconds > 0:
        steps_per_sec = step / elapsed_seconds
        remaining_steps = TOTAL_TIMESTEPS - step
        remaining_seconds = remaining_steps / steps_per_sec
    else:
        remaining_seconds = 0

    # 將秒數轉為時:分:秒格式 (例如 01:30:05)
    elapsed_str = str(datetime.timedelta(seconds=int(elapsed_seconds)))
    eta_str = str(datetime.timedelta(seconds=int(remaining_seconds)))
    # ============================================================

    # 3. 印出這一場的完整結果
    print("=" * 160)
    print(f"Episode: {episode_num} | Progress: {progress:.2f}% | Step: {step} | Score: {cumulative_reward:.2f} | Avg Reward(50): {avg_reward:.2f} | Epsilon: {dqn.epsilon:.4f} | Composite: {cumulative_custom_reward:.2f} | Time: {elapsed_str} | ETA: {eta_str}")

    # 4. 存下最佳模型 (依照 Gym 原始分數判定)
    if cumulative_reward > best_reward:
        best_reward = cumulative_reward
        model_path = os.path.join(CKPT_DIR, f"step_{step}_reward_{int(best_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), model_path)
        print(f"★ NEW BEST! Saved: {model_path}")
        
    # 4. 3060分以上就存檔備份
    if cumulative_reward > 3060:
        save_path = os.path.join(CKPT_DIR, f"success_step_{step}_reward_{int(cumulative_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), save_path)
        
    # 5. 定期備份 (每50萬步)
    if step % 500000 < 500: 
         save_path = os.path.join(CKPT_DIR, "checkpoint_latest.pth")
         torch.save(dqn.q_net.state_dict(), save_path)

env.close()
print("Training Finished!")