import gymnasium as gym
from stable_baselines3 import PPO

# 1. 載入環
env = gym.make("LunarLander-v3", render_mode="human")

# 2. 載入模型
model_path = "ppo_lunar_lander"
try:
    model = PPO.load(model_path)
    print(f"成功載入模型: {model_path}")
except FileNotFoundError:
    print("找不到模型檔案！請先執行 train_lander.py")
    exit()

# 3. 測試 5 場
episodes = 5
for ep in range(episodes):
    obs, info = env.reset()
    done = False
    truncated = False
    total_reward = 0
    
    while not (done or truncated):
        # 讓模型決定動作 (deterministic=True 代表不隨機，使用最強策略)
        action, _states = model.predict(obs, deterministic=True)
        
        # 執行動作
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        # 渲染畫面 (SB3 的 env.render 會自動處理)
        env.render()
        
    print(f"Episode {ep+1}: Score = {total_reward:.2f}")

env.close()