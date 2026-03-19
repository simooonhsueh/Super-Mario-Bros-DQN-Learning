"""
[PASS] success_step_4406516_reward_2847.pth | Score: 2872.00
[PASS] success_step_5068700_reward_2849.pth | Score: 2874.00
[PASS] success_step_5127608_reward_2848.pth | Score: 2873.00
[PASS] success_step_5359946_reward_2845.pth | Score: 2872.00
[PASS] success_step_5526543_reward_2860.pth | Score: 2872.00
"""

import os
import time
import numpy as np
import torch
import cv2
import gym
from gym.wrappers import FrameStack
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import torch.nn as nn
import torch.nn.functional as F

from DQN import DQN
from model import CustomCNN 

# ================= 設定區域 =================
ENV_NAME = 'SuperMarioBros-6-1-v0' # 測試 6-1
MODEL_PATH = "ckpt_6-1/success_step_5068700_reward_2849.pth" 
# ===========================================

# Wrapper 定義 (需與訓練一致)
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

def play_game():
    # 建立環境
    env = gym_super_mario_bros.make('SuperMarioBros-6-1-v0')
    
    if isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioWrapper(env)
    env = SkipFrame(env, skip=4)
    env = FrameStack(env, num_stack=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on: {device}")

    # 模型參數
    obs_shape = (4, 84, 84)
    n_actions = len(SIMPLE_MOVEMENT)
    
    # 初始化 DQN (這裡只需要用來載入權重)
    dqn = DQN(
        model=CustomCNN,
        state_dim=obs_shape,
        action_dim=n_actions,
        learning_rate=0,
        gamma=0.99,
        epsilon=0.0,      # test 時不需要探索
        target_update=0,
        device=device
    )
    
    # 檢查並載入模型
    if not os.path.exists(MODEL_PATH):
        print(f"找不到檔案: {MODEL_PATH}")
        return

    print(f"Loading model: {MODEL_PATH}")
    # 載入權重
    dqn.q_net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    dqn.q_net.eval() # 設定為評估模式

    # 重置環境
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)
    
    done = False
    total_reward = 0
    step_counter = 0
    print("Start Playing! Press 'q' to exit.")
    
    while not done:
        # ★★★ 關鍵修改：獲取畫面並放大顯示 ★★★
        
        # 1. 獲取原始 RGB 畫面 (numpy array)
        screen = env.unwrapped.render(mode='rgb_array') 
        
        if screen is not None:
            # 2. OpenCV 預設是 BGR，所以要從 RGB 轉 BGR
            screen = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
            
            # 3. 放大 4 倍
            scale = 4
            height, width = screen.shape[:2]
            # 使用 INTER_NEAREST 可以保持像素風格 (Pixel Art)，不會模糊
            screen = cv2.resize(screen, (width * scale, height * scale), interpolation=cv2.INTER_NEAREST)
            
            # 4. 顯示視窗
            cv2.imshow('Super Mario Bros 6-1 - Evaluation', screen)
            
            # 按 'q' 鍵可以提早結束
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # --- 下面是原本的 AI 決策邏輯 ---
        input_state = np.expand_dims(state, axis=0)
        input_tensor = torch.tensor(input_state, dtype=torch.float32, device=device)
        
        #--- 使用 DQN 決策動作 ---
        with torch.no_grad(): 
            q_values = dqn.q_net(input_tensor)
            action = torch.argmax(q_values, dim=1).item()
        
        next_state, reward, done, truncated, info = env.step(action)
        done = done or truncated
        
        # # ==========================================
        # # ★★★ 座標觀察區 (Observation Zone) ★★★
        # # ==========================================
        # step_counter += 1
        
        # x = info.get('x_pos', -1)
        # y = info.get('y_pos', -1)
        
        # # 1. [實時監控] 每 5 步印一次，看看他在平台上的高度
        # if step_counter % 5 == 0:
        #     print(f"Running... Step: {step_counter} | X: {x} | Y: {y}")

        # # 2. [死亡監控] 
        # if done and not info.get('flag_get', False):
        #     # 判斷一下是不是時間到死的 (時間到通常不算摔死)
        #     death_reason = "時間到" if info.get('time', 0) == 0 else "意外死亡"
            
        #     print(f"\n{death_reason}! 死亡瞬間座標 -> X: {x} | Y: {y}")
        #     print("-" * 30)

        #     # 這裡可以幫你預判一下 (根據經驗值)
        #     if y < 75 or y > 220:
        #         print("系統判定：【摔死 (Falling)】")
        #     else:
        #         print("系統判定：撞怪/撞陷阱 (Hit Enemy)】")
        #     print("-" * 30 + "\n")
        # # ==========================================

        state = np.array(next_state, dtype=np.float32)
        total_reward += reward
        
        time.sleep(0.05) 

    print(f"Game Over! Total Score: {total_reward}")
    
    env.close()
    cv2.destroyAllWindows() # 關閉 OpenCV 視窗

if __name__ == "__main__":
    play_game()