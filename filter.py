import os
import shutil # 用來移動檔案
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
from tqdm import tqdm # 進度條

from DQN import DQN

# ================= 設定區域 =================
# 1. ckpt 資料夾路徑
CKPT_FOLDER = "ckpt_1-1" 

# 2. 分數門檻
PASS_SCORE = 3063

# 3. 處理模式
DELETE_FAILED = False 

# 4.env
ENV = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')

# 5. 紀錄檔案名稱
FLAG_LOG_FILE = "success_flag_1-1.txt"
ELITE_LOG_FILE = "success_score_1-1.txt"
    
# ===========================================

# ========== 1. 類別定義 (保持原樣) ==========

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

class Basic_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, k_size, stride, is_BN):
        super(Basic_C2D_Block, self).__init__()
        self.conv_1 = nn.Conv2d(in_dim, out_dim, kernel_size=k_size, stride=stride, padding=k_size // 2)
        self.bn_1 = nn.BatchNorm2d(out_dim) if is_BN else nn.Identity()
        self.lrelu = nn.LeakyReLU(inplace=False)
    def forward(self, x):
        y = self.conv_1(x)
        y = self.bn_1(y)
        return self.lrelu(y)

class Res_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, num_blocks, stride=1):
        super(Res_C2D_Block, self).__init__()
        layers = []
        for i in range(num_blocks):
            layers.append(Basic_C2D_Block(in_dim if i == 0 else out_dim, out_dim, 3, stride if i == 0 else 1, False))
        self.blocks = nn.Sequential(*layers)
        self.adjust_residual = None
        if in_dim != out_dim or stride != 1:
            self.adjust_residual = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_dim),
            )
    def forward(self, x):
        residual = x
        if self.adjust_residual: residual = self.adjust_residual(x)
        y = self.blocks(x)
        y += residual
        return nn.LeakyReLU(inplace=False)(y)

class CustomCNN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CustomCNN, self).__init__()
        channels, _, _ = input_shape
        self.basic = Basic_C2D_Block(channels, 24, k_size=4, stride=4, is_BN=False)
        self.res1  = Res_C2D_Block(24, 48, num_blocks=2, stride=2)
        self.res2  = Res_C2D_Block(48, 96, num_blocks=2, stride=2)
        self.flatten = nn.Flatten()
        feature_size = 96 * 6 * 6 
        self.fc_adv = nn.Linear(feature_size, 512)
        self.adv_out = nn.Linear(512, num_actions)
        self.fc_val = nn.Linear(feature_size, 512)
        self.val_out = nn.Linear(512, 1)

    def forward(self, x):
        x = self.basic(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.flatten(x)
        adv = F.relu(self.fc_adv(x))
        adv = self.adv_out(adv)
        val = F.relu(self.fc_val(x))
        val = self.val_out(val)
        return val + (adv - adv.mean(dim=1, keepdim=True))

# ========== 2. 批量測試邏輯(reward) ==========

def batch_test_score():
    # 建立環境
    env = ENV
    if isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioWrapper(env)
    env = SkipFrame(env, skip=4)
    env = FrameStack(env, num_stack=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Batch Testing on: {device}")

    # 初始化模型結構
    obs_shape = (4, 84, 84)
    n_actions = len(SIMPLE_MOVEMENT)
    
    dqn = DQN(
        model=CustomCNN,
        state_dim=obs_shape,
        action_dim=n_actions,
        learning_rate=0,
        gamma=0.99,
        epsilon=0.0, 
        target_update=0,
        device=device
    )

    # 取得資料夾內所有 .pth 檔案
    if not os.path.exists(CKPT_FOLDER):
        print(f"Error: 資料夾 {CKPT_FOLDER} 不存在！")
        return

    all_files = [f for f in os.listdir(CKPT_FOLDER) if f.endswith(".pth")]
    all_files.sort() # 排序一下比較好閱讀
    
    print(f"找到 {len(all_files)} 個模型檔案，開始測試...")

    # 準備紀錄檔
    log_file = open(ELITE_LOG_FILE, "w")
    log_file.write(f"Testing Started at {time.ctime()}\n")
    log_file.write("=========================================\n")

    # 準備失敗檔案的資料夾 (如果選擇不刪除)
    failed_dir = os.path.join(CKPT_FOLDER, "not_that_good_models")
    if not DELETE_FAILED and not os.path.exists(failed_dir):
        os.makedirs(failed_dir)

    # 使用 tqdm 顯示進度條
    for filename in tqdm(all_files, desc="Evaluating Models"):
        file_path = os.path.join(CKPT_FOLDER, filename)
        
        try:
            # 載入權重
            dqn.q_net.load_state_dict(torch.load(file_path, map_location=device))
            dqn.q_net.eval()
            
            # 開始測試
            state, info = env.reset()
            state = np.array(state, dtype=np.float32)
            done = False
            total_reward = 0
            
            while not done:
                # 這裡不 render 畫面，追求最高速度
                input_state = np.expand_dims(state, axis=0)
                input_tensor = torch.tensor(input_state, dtype=torch.float32, device=device)
                
                with torch.no_grad():
                    q_values = dqn.q_net(input_tensor)
                    action = torch.argmax(q_values, dim=1).item()
                
                next_state, reward, done, truncated, info = env.step(action)
                done = done or truncated
                state = np.array(next_state, dtype=np.float32)
                total_reward += reward

            # 測試結束，判斷結果
            if total_reward > PASS_SCORE:
                # 通關！
                msg = f"[PASS] {filename} | Score: {total_reward:.2f}"
                # print(msg) # 如果不想刷屏可以註解掉
                log_file.write(msg + "\n")
                log_file.flush() # 確保寫入
            else:
                # 失敗...
                # print(f"[FAIL] {filename} | Score: {total_reward:.2f}")
                
                # 處理失敗檔案
                if DELETE_FAILED:
                    os.remove(file_path) # 直接刪除
                else:
                    # 移動到失敗資料夾
                    shutil.move(file_path, os.path.join(failed_dir, filename))

        except Exception as e:
            print(f"\nError processing {filename}: {e}")
            continue

    log_file.write("=========================================\n")
    log_file.write(f"Testing Finished at {time.ctime()}\n")
    log_file.close()
    env.close()
    
    print("\n所有測試完成！")
    print(f"通關紀錄已儲存於: {ELITE_LOG_FILE}")
    if not DELETE_FAILED:
        print(f"失敗的模型已移動至: {failed_dir}")
    else:
        print("失敗的模型已全部刪除。")
# ================================================================================

# ========== 3. 批量測試邏輯(flag) ==========
def batch_test_flag():
    # 建立環境
    env = ENV
    if isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = MarioWrapper(env)
    env = SkipFrame(env, skip=4)
    env = FrameStack(env, num_stack=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Batch Testing on: {device}")

    # 初始化模型結構
    obs_shape = (4, 84, 84)
    n_actions = len(SIMPLE_MOVEMENT)
    
    dqn = DQN(
        model=CustomCNN,
        state_dim=obs_shape,
        action_dim=n_actions,
        learning_rate=0,
        gamma=0.99,
        epsilon=0.0, 
        target_update=0,
        device=device
    )

    if not os.path.exists(CKPT_FOLDER):
        print(f"Error: 資料夾 {CKPT_FOLDER} 不存在！")
        return

    all_files = [f for f in os.listdir(CKPT_FOLDER) if f.endswith(".pth")]
    all_files.sort()
    
    print(f"找到 {len(all_files)} 個模型檔案，開始測試 'Flag Get'...")

    # 準備紀錄檔
    log_file = open(FLAG_LOG_FILE, "w")
    log_file.write(f"Flag Testing Started at {time.ctime()}\n")
    log_file.write("=========================================\n")

    failed_dir = os.path.join(CKPT_FOLDER, "failed_models")
    if not DELETE_FAILED and not os.path.exists(failed_dir):
        os.makedirs(failed_dir)

    # ★★★ 新增：用來儲存成功模型的清單 ★★★
    passed_models = [] 

    for filename in tqdm(all_files, desc="Checking Flags"):
        file_path = os.path.join(CKPT_FOLDER, filename)
        
        try:
            # 載入權重
            dqn.q_net.load_state_dict(torch.load(file_path, map_location=device))
            dqn.q_net.eval()
            
            state, info = env.reset()
            state = np.array(state, dtype=np.float32)
            done = False
            
            flag_reached = False 
            total_reward = 0 # 累計該場 Reward
            
            while not done:
                input_state = np.expand_dims(state, axis=0)
                input_tensor = torch.tensor(input_state, dtype=torch.float32, device=device)
                
                with torch.no_grad():
                    q_values = dqn.q_net(input_tensor)
                    action = torch.argmax(q_values, dim=1).item()
                
                next_state, reward, done, truncated, info = env.step(action)
                done = done or truncated

                total_reward += reward # 累計分數

                # 檢查是否奪旗
                if info.get('flag_get', False):
                    flag_reached = True

                state = np.array(next_state, dtype=np.float32)

            # 測試結束，判定結果
            if flag_reached:
                # 成功：加入清單並顯示
                msg = f"[PASS] {filename} | Reward: {total_reward:.2f}"
                print(f"\n奪旗成功! {msg}") 
                
                log_file.write(msg + "\n")
                log_file.flush()
                
                # 將檔名與分數存入清單，方便最後列表
                passed_models.append((filename, total_reward))
            else:
                # 失敗處理
                if DELETE_FAILED:
                    os.remove(file_path)
                else:
                    shutil.move(file_path, os.path.join(failed_dir, filename))

        except Exception as e:
            print(f"\nError processing {filename}: {e}")
            continue

    log_file.write("=========================================\n")
    log_file.write(f"Testing Finished. Total Pass: {len(passed_models)}/{len(all_files)}\n")
    log_file.close()
    env.close()
    
    # ★★★ 最後顯示總結清單 ★★★
    print("\n" + "="*50)
    print(f"測試完成！共有 {len(passed_models)} 個模型成功奪旗。")
    print("="*50)
    
    if passed_models:
        print(f"{'Model Name':<50} | {'Reward':<10}")
        print("-" * 65)
        # 依照分數高低排序 (分數高的在上面)
        passed_models.sort(key=lambda x: x[1], reverse=True)
        
        for name, score in passed_models:
            print(f"{name:<50} | {score:.2f}")
    else:
        print("沒有任何模型到達旗桿。")
    print("="*50)
# ================================================================================
if __name__ == "__main__":
    batch_test_score()
    # batch_test_flag()
