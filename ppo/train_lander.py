import gymnasium as gym
from stable_baselines3 import PPO
import os

# 1. 建立環境
env = gym.make("LunarLander-v3", render_mode=None)

# 2. 建立 PPO 模型
# MlpPolicy: 輸入是數值向量的環境
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_lander_tensorboard/")

# 3. 設定訓練步數
TOTAL_TIMESTEPS = int(2e6) 

print(f"開始訓練 PPO... 目標步數: {TOTAL_TIMESTEPS}")
model.learn(total_timesteps=TOTAL_TIMESTEPS)

# 4. 存檔
model_path = "ppo_lunar_lander"
model.save(model_path)
print(f"訓練完成！模型已儲存為 {model_path}.zip")

# 關閉環境
env.close()