import os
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
from utils import preprocess_frame 
from reward import *
from model import CustomCNN
from DQN import DQN, ReplayMemory

# ========== 1. 定義 Helper Wrappers (保持不變) ==========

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

# ========== 3. 參數設定 (接關專用) ==========
LR = 1e-4              
BATCH_SIZE = 256
GAMMA = 0.99
MEMORY_SIZE = int(5e5) 
EPSILON_START = 1.0       
EPSILON_END = 0.01        
EPSILON_DECAY = 0.9999975 
TARGET_UPDATE = 2000      
VISUALIZE = False         
MAX_STAGNATION_STEPS = 80 

# ★ 設定接關資訊
LOAD_MODEL_PATH = "ckpt/step_3505791_reward_3066.pth"  # 指定你的檔案
START_STEP = 3505791  # 你的檔案步數
# 目標再跑 200 萬步 => 350萬 + 200萬 = 550萬
TOTAL_TIMESTEPS = START_STEP + 2000000 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ========== 4. DQN 初始化與讀檔 ==========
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

# ★★★ 核心：載入舊模型 ★★★
if os.path.exists(LOAD_MODEL_PATH):
    print(f"Loading model from: {LOAD_MODEL_PATH}")
    loaded_state = torch.load(LOAD_MODEL_PATH, map_location=device)
    
    # 載入權重
    dqn.q_net.load_state_dict(loaded_state)
    dqn.tgt_q_net.load_state_dict(loaded_state)
    
    # 重算 Epsilon
    # 公式: Start * (Decay ^ Step)
    current_epsilon = EPSILON_START * (EPSILON_DECAY ** START_STEP)
    dqn.epsilon = max(EPSILON_END, current_epsilon)
    
    print(f"Successfully Resumed!")
    print(f"Start Step: {START_STEP}")
    print(f"Target Step: {TOTAL_TIMESTEPS}")
    print(f"Recalculated Epsilon: {dqn.epsilon:.5f}")
else:
    print(f"❌ Error: 找不到檔案 {LOAD_MODEL_PATH}")
    print("請確認檔案路徑是否正確！")
    exit()

# 用於計算平均分數的佇列
reward_history = deque(maxlen=50)

# ========== 5. 訓練迴圈 (接關版) ==========
# 直接將 step 設為讀取的步數
step = START_STEP
episode_num = 0

print(f"Resuming Training... Target: {TOTAL_TIMESTEPS}")

while step < TOTAL_TIMESTEPS:
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)

    done = False
    prev_info = info.copy() if isinstance(info, dict) else {}
    if "x_pos" not in prev_info: 
        prev_info = {"x_pos": 0, "coins": 0, "life": 2}
        
    cumulative_reward = 0 
    stagnation_time = 0
    episode_num += 1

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

        if len(memory) >= BATCH_SIZE and step % 4 == 0:
            batch = memory.sample(BATCH_SIZE)
            state_dict = {
                'states': batch[0], 'actions': batch[1], 'rewards': batch[2],
                'next_states': batch[3], 'dones': batch[4],
            }
            dqn.train_per_step(state_dict)

        if dqn.epsilon > EPSILON_END:
            dqn.epsilon *= EPSILON_DECAY
            
        prev_info = info
        step += 1
        
        if step >= TOTAL_TIMESTEPS:
            break
            
        if VISUALIZE:
            env.render()

    # 回合結束更新統計
    reward_history.append(cumulative_reward)
    avg_reward = np.mean(reward_history)
    
    # 計算進度百分比 (基於本次追加的 200 萬步來算比較直觀，或是基於總步數)
    # 這裡顯示基於總目標 550 萬步的進度
    progress = (step / TOTAL_TIMESTEPS) * 100
    
    print(f"Episode: {episode_num} | Progress: {progress:.2f}% | Step: {step}/{TOTAL_TIMESTEPS} | Score: {cumulative_reward:.2f} | Avg (50): {avg_reward:.2f} | Epsilon: {dqn.epsilon:.4f}")

    # 存檔邏輯
    if cumulative_reward > best_reward:
        best_reward = cumulative_reward
        model_path = os.path.join("ckpt", f"step_{step}_reward_{int(best_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), model_path)
        print(f"★ NEW BEST! Saved: {model_path}")
        
    if cumulative_reward > 3000:
        save_path = os.path.join("ckpt", f"success_step_{step}_reward_{int(cumulative_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), save_path)
        
    if step % 500000 < 500: 
         save_path = os.path.join("ckpt", "checkpoint_latest.pth")
         torch.save(dqn.q_net.state_dict(), save_path)

env.close()
print("Extended Training Finished!")