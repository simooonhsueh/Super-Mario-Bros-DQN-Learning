import matplotlib.pyplot as plt
import re
import os

# ★ 設定你的 Log 檔名
LOG_FILE = 'training_log_1-1_composite.txt'

def parse_log(filename):
    steps = []
    gym_scores = []
    avg_scores = []
    composite_rewards = []
    
    # 你的 Log 格式範例:
    # ... | Step: 4997341 | Score: 3064.00 | Avg Reward(50): 2687.96 | ... | Composite: 3289.40 | ...
    
    # ★★★ 修正後的 Regex Pattern ★★★
    # 1. Step: 改成只抓數字 (\d+)，拿掉原本後面的 /\d+
    # 2. 使用 .*? 來忽略中間的分隔符號 (如 | )，這樣比較不容易出錯
    pattern = re.compile(
        r"Step:\s+(\d+)"                 # 抓取 Step 後面的數字
        r".*?"                           # 忽略中間的字元
        r"Score:\s+([-\d.]+)"            # 抓取 Score
        r".*?"
        r"Avg Reward\(50\):\s+([-\d.]+)" # 抓取 Avg Reward(50)
        r".*?"
        r"Composite:\s+([-\d.]+)"        # 抓取 Composite
    )
    
    if not os.path.exists(filename):
        print(f"錯誤: 找不到檔案 {filename}")
        return [], [], [], []

    print(f"正在讀取 {filename} ...")
    
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                try:
                    steps.append(int(match.group(1)))
                    gym_scores.append(float(match.group(2)))
                    avg_scores.append(float(match.group(3)))
                    composite_rewards.append(float(match.group(4)))
                except ValueError:
                    continue
                
    return steps, gym_scores, avg_scores, composite_rewards

def plot_data(steps, gym_scores, avg_scores, composite_rewards):
    plt.figure(figsize=(14, 7))
    
    # 1. 畫出原始 Gym 分數 (背景雜訊，用淺色)
    plt.plot(steps, gym_scores, label='Gym Score (Raw)', color='lightblue', alpha=0.4, linewidth=1)
    
    # 2. 畫出複合獎勵 (你設計的 7合1 分數，用淺橘色)
    plt.plot(steps, composite_rewards, label='Composite Reward', color='orange', alpha=0.4, linewidth=1)

    # 3. 畫出平均分數 (最重要的趨勢線，用深紅色)
    plt.plot(steps, avg_scores, label='Avg Reward (Last 50)', color='red', linewidth=2.5)
    
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('Score / Reward', fontsize=12)
    plt.title('Training Progress: Gym Score vs Composite Reward', fontsize=14)
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 自動調整排版
    plt.tight_layout()
    
    # 存檔
    output_img = 'training_curve_composite.png'
    plt.savefig(output_img)
    print(f"圖表已繪製並儲存為: {output_img}")
    
    # 顯示
    plt.show()

if __name__ == "__main__":
    steps, gym_s, avg_s, comp_r = parse_log(LOG_FILE)
    
    if len(steps) > 0:
        print(f"成功讀取 {len(steps)} 筆數據，開始繪圖...")
        plot_data(steps, gym_s, avg_s, comp_r)
    else:
        print("沒有讀取到任何數據，請檢查 Log 檔案內容格式是否正確。")