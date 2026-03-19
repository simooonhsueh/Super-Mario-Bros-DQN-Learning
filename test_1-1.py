"""
best models for 1-1 level:
[PASS] success_step_3011501_reward_3063.pth | Score: 3067.00
[PASS] success_step_5235130_reward_3061.pth | Score: 3068.00
[PASS] success_step_5725929_reward_3064.pth | Score: 3066.00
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

from DQN import DQN
from model import CustomCNN 

# ==========================================
# 設定你的模型路徑
# ==========================================
MODEL_PATH = "ckpt_1-1/success_step_5235130_reward_3061.pth" 

# ========== 1. 環境 Wrappers (必須與訓練時一致) ==========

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
        return self._process_frame(obs), {}

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 4:
            obs, reward, done, info = result
            truncated = False
        else:
            obs, reward, done, truncated, info = result
        return self._process_frame(obs), reward, done, truncated, info

    def _process_frame(self, frame):
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

# ========== 2. 測試主程式  ==========

def play_game():
    # 建立環境
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    
    # 移除 TimeLimit 限制 (避免玩太久被強制中斷)
    if isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
        
    # 設定動作空間與 Wrapper 管道 (Pipeline)
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioWrapper(env)
    env = SkipFrame(env, skip=4)
    env = FrameStack(env, num_stack=4)

    # 設定裝置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on: {device}")

    # 參數設定
    obs_shape = (4, 84, 84)
    n_actions = len(SIMPLE_MOVEMENT)
    
    # 初始化 DQN Agent
    dqn = DQN(
        model=CustomCNN, # 這裡直接使用 import 進來的 class
        state_dim=obs_shape,
        action_dim=n_actions,
        learning_rate=0, # 測試時不需要更新，設為 0 即可
        gamma=0.99,
        epsilon=0.0,     # 測試時完全關閉隨機探索 (Greedy Policy)
        target_update=0,
        device=device
    )
   
    # 載入權重
    if not os.path.exists(MODEL_PATH):
        print(f"錯誤: 找不到模型檔案: {MODEL_PATH}")
        return

    print(f"Loading model weights from: {MODEL_PATH}")
    try:
        dqn.q_net.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        dqn.q_net.eval() # 設定為評估模式
    except Exception as e:
        print(f"載入模型失敗: {e}")
        return

    # 開始遊戲
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)
    
    done = False
    total_reward = 0
    
    print("Start Playing! Press 'q' to exit.")
    
    while not done:
        # 取得高解析度原始畫面 (用於顯示)
        screen = env.unwrapped.render(mode='rgb_array')
        
        if screen is not None:
            # 1. 轉色 (RGB -> BGR，因為 OpenCV 使用 BGR)
            screen = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
            
            # 2. 放大 4 倍 (Upscaling) 以便觀察細節
            scale = 4
            height, width = screen.shape[:2]
            screen = cv2.resize(screen, (width * scale, height * scale), interpolation=cv2.INTER_NEAREST)
            
            # 3. 顯示視窗
            cv2.imshow('Super Mario Bros 1-1 - Evaluation', screen)
            
            # 按 'q' 鍵退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 準備輸入資料 (增加 Batch 維度: [4, 84, 84] -> [1, 4, 84, 84])
        input_state = np.expand_dims(state, axis=0)
        input_tensor = torch.tensor(input_state, dtype=torch.float32, device=device)
        
        # 模型決策 (不計算梯度)
        with torch.no_grad():
            q_values = dqn.q_net(input_tensor)
            action = torch.argmax(q_values, dim=1).item()
        
        # 執行動作
        next_state, reward, done, truncated, info = env.step(action)
        done = done or truncated
        
        # 更新狀態
        state = np.array(next_state, dtype=np.float32)
        total_reward += reward
        
        # 控制播放速度 (避免跑太快看不清楚)
        time.sleep(0.05)

    print(f"Game Over! Total Score: {total_reward}")
    env.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    play_game()