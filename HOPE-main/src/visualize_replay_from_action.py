import pickle
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from configs import WHEEL_BASE

# ====== 配置区 ======
# 路径：请替换为你的pkl/json文件路径
# 支持只用json文件
json_path = os.path.join(os.path.dirname(__file__), 'output', 'run_1766467857', 'path_data_0.json')
pkl_path = os.path.splitext(json_path)[0] + '.pkl'
# ====================

def load_data(pkl_path, json_path):
    pkl_data = None
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            pkl_data = pickle.load(f)
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    return pkl_data, json_data

def rollout_trajectory(start, steer_list, speed_list, wheel_base, step_length):
    x, y, yaw = start
    xs, ys, yaws = [x], [y], [yaw]
    for steer, speed in zip(steer_list, speed_list):
        # 单步运动学模型，speed带符号，自动支持前进/倒退
        x += speed * np.cos(yaw)
        y += speed * np.sin(yaw)
        yaw += speed / wheel_base * np.tan(steer)
        xs.append(x)
        ys.append(y)
        yaws.append(yaw)
    return np.array(xs), np.array(ys), np.array(yaws)

def main():
    pkl_data, json_data = load_data(pkl_path, json_path)
    # 取初始状态
    start = (pkl_data['start'] if pkl_data and 'start' in pkl_data else json_data['start'])
    # 取steer和speed
    steer_list = np.array(pkl_data['steer_list'] if pkl_data and 'steer_list' in pkl_data else json_data['steer_list'])
    speed_list = np.array(pkl_data['speed_physical_list'] if pkl_data and 'speed_physical_list' in pkl_data else json_data['speed_physical_list'])
    # 取原始轨迹
    x_ref = np.array(pkl_data['x_list'] if pkl_data and 'x_list' in pkl_data else json_data['x_list'])
    y_ref = np.array(pkl_data['y_list'] if pkl_data and 'y_list' in pkl_data else json_data['y_list'])
    yaw_ref = np.array(pkl_data['yaw_list'] if pkl_data and 'yaw_list' in pkl_data else json_data['yaw_list'])
    # 还原轨迹
    xs, ys, yaws = rollout_trajectory(start, steer_list, speed_list, WHEEL_BASE, step_length=1.0)
    # 画图
    plt.figure(figsize=(8, 6))
    plt.plot(x_ref, y_ref, label='Reference XY (from xyyaw)', linewidth=2)
    plt.plot(xs, ys, '--', label='Reconstructed XY (from steer & speed)')
    plt.legend()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Trajectory Comparison')
    plt.axis('equal')
    plt.show()

if __name__ == '__main__':
    main()
