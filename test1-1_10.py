"""
自動測試 10 個 Super Mario Bros 模型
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
# 1. 設定模型資料夾與檔案列表
# ==========================================
MODEL_DIR = "ckpt_composite_reward"  # 請確認您的模型都在這個資料夾內

# 您提供的 10 個模型檔案
MODEL_LIST = [
    "success_step_4061486_reward_3061.pth",
    "success_step_4176515_reward_3061.pth",
    "success_step_4185507_reward_3061.pth",
    "success_step_4579632_reward_3064.pth",
    "success_step_4603765_reward_3063.pth",
    "success_step_4644206_reward_3065.pth",
    "success_step_4718814_reward_3061.pth",
    "success_step_4772073_reward_3063.pth",
    "success_step_4796403_reward_3062.pth",
    "success_step_4796693_reward_3063.pth"
]

# ========== 2. 環境 Wrappers (保持不變) ==========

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

# ========== 3. 單次測試函式 (修改為接受檔名並回傳分數) ==========

def run_single_model(model_filename):
    """
    載入指定的模型檔案並執行一場遊戲
    回傳: 該場遊戲的總分
    """
    model_path = os.path.join(MODEL_DIR, model_filename)

    # 檢查檔案是否存在
    if not os.path.exists(model_path):
        print(f"錯誤: 找不到檔案 {model_path}，跳過...")
        return 0.0

    # 建立環境
    env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
    if isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioWrapper(env)
    env = SkipFrame(env, skip=4)
    env = FrameStack(env, num_stack=4)

    # 設定裝置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 初始化 DQN Agent
    dqn = DQN(
        model=CustomCNN,
        state_dim=(4, 84, 84),
        action_dim=len(SIMPLE_MOVEMENT),
        learning_rate=0,
        gamma=0.99,
        epsilon=0.0, # 關閉隨機探索
        target_update=0,
        device=device
    )

    # 載入權重
    try:
        dqn.q_net.load_state_dict(torch.load(model_path, map_location=device))
        dqn.q_net.eval()
    except Exception as e:
        print(f"載入模型失敗 {model_filename}: {e}")
        env.close()
        return 0.0

    # 開始遊戲
    state, info = env.reset()
    state = np.array(state, dtype=np.float32)
    done = False
    total_reward = 0
    
    # 視窗標題顯示當前模型
    window_name = f'Testing: {model_filename}'

    while not done:
        # 顯示畫面
        screen = env.unwrapped.render(mode='rgb_array')
        if screen is not None:
            screen = cv2.cvtColor(screen, cv2.COLOR_RGB2BGR)
            scale = 4
            h, w = screen.shape[:2]
            screen = cv2.resize(screen, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
            
            # 在畫面上印出分數
            cv2.putText(screen, f"Score: {int(total_reward)}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow(window_name, screen)
            
            # 按 'q' 可以跳過當前這個模型，直接進下一個
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"使用者跳過模型: {model_filename}")
                break

        # 模型決策
        input_state = np.expand_dims(state, axis=0)
        input_tensor = torch.tensor(input_state, dtype=torch.float32, device=device)
        
        with torch.no_grad():
            q_values = dqn.q_net(input_tensor)
            action = torch.argmax(q_values, dim=1).item()
        
        next_state, reward, done, truncated, info = env.step(action)
        done = done or truncated
        state = np.array(next_state, dtype=np.float32)
        total_reward += reward
        
        time.sleep(0.03) 

    env.close()
    cv2.destroyWindow(window_name) # 關閉該視窗
    return total_reward

# ========== 4. 主程式迴圈 ==========

if __name__ == "__main__":
    print(f"準備測試 {len(MODEL_LIST)} 個模型...\n")
    print("提示：遊戲視窗中按 'q' 可跳過當前模型\n")
    print("-" * 60)
    
    results = []

    for model_file in MODEL_LIST:
        # 執行單次測試
        score = run_single_model(model_file)
        
        # 印出符合您要求的格式
        result_str = f"[PASS] {model_file} | Score: {score:.2f}"
        print(result_str)
        results.append(result_str)
        
        # 稍作暫停
        time.sleep(1)

    print("-" * 60)
    print("所有模型測試完畢！匯總結果：")
    for res in results:
        print(res)