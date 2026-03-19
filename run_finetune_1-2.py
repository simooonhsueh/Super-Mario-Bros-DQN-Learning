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

# 引用你的模組
from reward import *
from model import CustomCNN
from DQN import DQN, ReplayMemory

# ========== 0. Logger 設定 ==========
class Logger(object):
    def __init__(self, filename='training_log_1-2_resume.txt'): # Log 檔名區隔開來
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')  

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger()

# ========== 1. Helper Wrappers (保持不變) ==========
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
            if done: break
        return obs, total_reward, done, truncated, info

class MarioWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(84, 84), dtype=np.uint8)
    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        if isinstance(obs, tuple): obs = obs[0]
        return self._process_frame(obs), {} 
    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4: obs, reward, done, info = result; truncated = False
        else: obs, reward, done, truncated, info = result
        return self._process_frame(obs), reward, done, truncated, info
    def _process_frame(self, frame):
        if frame.ndim == 3: frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

# ========== 2. 環境設置 (1-2) ==========
ENV_NAME = 'SuperMarioBros-1-2-v0' 
env = gym_super_mario_bros.make(ENV_NAME)
if isinstance(env, gym.wrappers.TimeLimit): env = env.env
env = JoypadSpace(env, SIMPLE_MOVEMENT)
env = MarioWrapper(env)
env = SkipFrame(env, skip=4)
env = FrameStack(env, num_stack=4)
print(f"Final env: {env}")

# ========== 3. 參數設定 (接關專用) ==========
LR = 1e-4              
BATCH_SIZE = 256
GAMMA = 0.99
MEMORY_SIZE = int(5e5) 

EPSILON_START = 1.0        
EPSILON_END = 0.01        
EPSILON_DECAY = 0.999999 
TARGET_UPDATE = 2000      
VISUALIZE = False         
MAX_STAGNATION_STEPS = 80 

# ★ 接關資訊設定區 ★
# 請確認這個檔案路徑是正確的 (指向你最好的那個模型)
# 假設放在 ckpt_1-2 資料夾
LOAD_MODEL_PATH = "ckpt_1-2/step_5093368_reward_2935.pth" 
START_STEP = 5093368  # 檔案名稱上的步數
TOTAL_TIMESTEPS = START_STEP + 2000000 # 再加 200 萬步

# 存檔資料夾 (開一個新的，專門放這波的高分模型)
CKPT_DIR = "ckpt_1-2_resume"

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
os.makedirs(CKPT_DIR, exist_ok=True)
best_reward = 2935 # 預設目前最佳就是你讀取的這個分數

# ★★★ 載入舊模型邏輯 ★★★
if os.path.exists(LOAD_MODEL_PATH):
    print(f"Loading model from: {LOAD_MODEL_PATH}")
    loaded_state = torch.load(LOAD_MODEL_PATH, map_location=device)
    
    dqn.q_net.load_state_dict(loaded_state)
    dqn.tgt_q_net.load_state_dict(loaded_state) # 注意這裡用 tgt_q_net
    
    # 重算 Epsilon
    # 500萬步後，算出來一定遠小於 0.01，所以 max 會把它鎖在 0.01
    current_epsilon = EPSILON_START * (EPSILON_DECAY ** START_STEP)
    dqn.epsilon = max(EPSILON_END, current_epsilon)
    
    print(f"Successfully Resumed 1-2 Training!")
    print(f"Start Step: {START_STEP}")
    print(f"Target Step: {TOTAL_TIMESTEPS}")
    print(f"Epsilon set to: {dqn.epsilon:.5f} (Master Mode)")
else:
    print(f"Error: 找不到檔案 {LOAD_MODEL_PATH}")
    exit()

reward_history = deque(maxlen=50)

# ========== 5. 訓練迴圈 ==========
step = START_STEP
episode_num = 0

print(f"Resuming Training... Target: {TOTAL_TIMESTEPS}")
start_time = time.time() # 計時開始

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

    # 回合結束更新
    reward_history.append(cumulative_reward)
    avg_reward = np.mean(reward_history)
    
    # 計算進度與時間
    progress = ((step - START_STEP) / 2000000) * 100 
    
    current_time = time.time()
    elapsed_seconds = current_time - start_time
    if elapsed_seconds > 0:
        steps_per_sec = (step - START_STEP) / elapsed_seconds
        remaining_steps = TOTAL_TIMESTEPS - step
        remaining_seconds = remaining_steps / steps_per_sec
    else:
        remaining_seconds = 0
    
    elapsed_str = str(datetime.timedelta(seconds=int(elapsed_seconds)))
    eta_str = str(datetime.timedelta(seconds=int(remaining_seconds)))

    print("=" * 160)
    print(f"Episode: {episode_num} | Progress: {progress:.2f}% | Step: {step}/{TOTAL_TIMESTEPS} | Score: {cumulative_reward:.2f} | Avg (50): {avg_reward:.2f} | Eps: {dqn.epsilon:.4f} | Time: {elapsed_str} | ETA: {eta_str}")

    # 收錄所有 2700 分以上的模型
    if cumulative_reward > 2700:
        save_path = os.path.join(CKPT_DIR, f"success_step_{step}_reward_{int(cumulative_reward)}.pth")
        torch.save(dqn.q_net.state_dict(), save_path)
        print(f"★ ELITE MODEL SAVED! ({cumulative_reward}) -> {save_path}")

    # 還是保留原本的 Best Reward 更新機制
    if cumulative_reward > best_reward:
        best_reward = cumulative_reward
        
    # 定期存檔
    if step % 500000 < 500: 
         save_path = os.path.join(CKPT_DIR, "checkpoint_latest.pth")
         torch.save(dqn.q_net.state_dict(), save_path)

env.close()
print("Resume Training Finished!")