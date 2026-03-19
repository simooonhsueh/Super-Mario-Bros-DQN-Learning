import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import cv2

# ========== 原本的函式==========
def get_coin_reward(info, reward, prev_info):
    total_reward = reward

    total_reward += (info['coins'] - prev_info['coins']) * 10

    return total_reward

# ========== 7 個獨立行為函式 ==========
def distance_progress(info, reward, prev_info, done):
    """ 進度獎勵: 鼓勵向右探索 """
    return reward 

def coin_bonus(info, prev_info):
    """ 金幣獎勵: 額外給予吃金幣的分數"""
    diff = info['coins'] - prev_info['coins']
    if diff > 0:
        return diff * 20.0 # 一顆金幣給 20 分 (比原本的 10 分更高)
    return 0.0

def enemy_kill_bonus(info, prev_info):
    """ 殺敵獎勵"""
    score_diff = info['score'] - prev_info['score']
    coin_diff = info['coins'] - prev_info['coins']
    
    # 扣除金幣分數(200)後，剩下的戰鬥分數
    combat_score = score_diff - (coin_diff * 200)
    
    if combat_score > 0:
        return combat_score * 0.1 # 給予殺敵分數的10%作為獎勵
    return 0.0

def jump_incentive(info):
    """ 跳躍獎勵: 鼓勵保持活躍 (避免在地板上摩擦)"""
    # 1-1 地板高度約為 79
    if info['y_pos'] > 80:
        return 0.1 # 空中每一幀給 0.1 分
    return 0.0

def time_penalty(info, prev_info):
    """時間壓力: 如果時間過太久，給予懲罰"""
    if info['x_pos'] == prev_info['x_pos']:
        return -0.5
    return 0.0

def death_penalty(info, prev_info, done):
    """死亡重罰"""
    if done and info['life'] < prev_info['life']:
        return -50.0 # 死掉扣 50 分
    return 0.0

def flag_victory(info):
    """奪旗大獎: 通關給予大獎勵"""
    if info.get('flag_get', False):
        return 100.0 # 碰到旗桿額外給 100
    return 0.0

# ========== 最終組合函式 (run 中呼叫) ==========

def get_composite_reward(info, reward, prev_info, done):
    """
    上述 7 種獎勵加權總合
    """
    total_custom_reward = 0.0
    
    # 1. 基礎距離 (Gym reward)
    total_custom_reward += distance_progress(info, reward, prev_info, done)
    
    # 2. 金幣
    total_custom_reward += coin_bonus(info, prev_info)
    
    # 3. 殺敵
    total_custom_reward += enemy_kill_bonus(info, prev_info)
    
    # 4. 跳躍
    total_custom_reward += jump_incentive(info)
    
    # 5. 時間/停滯懲罰
    total_custom_reward += time_penalty(info, prev_info)
    
    # 6. 死亡懲罰
    total_custom_reward += death_penalty(info, prev_info, done)
    
    # 7. 奪旗獎勵
    total_custom_reward += flag_victory(info)
    
    return total_custom_reward




