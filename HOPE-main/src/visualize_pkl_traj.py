import pickle
import numpy as np
import matplotlib.pyplot as plt
from env.vehicle import KSModel, State
from configs import *
import os

# 自动查找最新的pkl文件
def find_latest_pkl(output_dir):
    all_files = []
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            if file.endswith('.pkl') and file.startswith('path_data_'):
                all_files.append(os.path.join(root, file))
    if not all_files:
        raise FileNotFoundError('No path_data_*.pkl found!')
    return max(all_files, key=os.path.getmtime)

# 你可以修改这里的路径
data_path = find_latest_pkl('output')
print(f'加载数据: {data_path}')
with open(data_path, 'rb') as f:
    data = pickle.load(f)

# 打印主要内容
print('start:', data['start'])
print('goal:', data['goal'])
print('map_level:', data['map_level'])
print('obstacles (count):', len(data['obstacles']))
print('轨迹点数:', len(data['x_list']))
print('steer_list:', data['steer_list'][:10], '...')
print('speed_list:', data['speed_list'][:10], '...')

# 原始轨迹
x_gt, y_gt, yaw_gt = data['x_list'], data['y_list'], data['yaw_list']
steer_list, speed_list = data['steer_list'], data['speed_list']
start = data['start']

# 用KSModel重建轨迹
ks_model = KSModel(WHEEL_BASE, STEP_LENGTH, NUM_STEP, VALID_SPEED, VALID_STEER)
state = State(start)
x_sim, y_sim, yaw_sim = [state.loc.x], [state.loc.y], [state.heading]
for steer, speed in zip(steer_list, speed_list):
    state = ks_model.step(state, [steer, speed], step_time=1)
    x_sim.append(state.loc.x)
    y_sim.append(state.loc.y)
    yaw_sim.append(state.heading)

# 可视化
plt.figure(figsize=(8,8))
# 绘制障碍物
for obs in data['obstacles']:
    obs = np.array(obs)
    plt.fill(obs[:,0], obs[:,1], color='gray', alpha=0.5, label='Obstacle' if 'Obstacle' not in plt.gca().get_legend_handles_labels()[1] else None)
# 绘制轨迹
plt.plot(x_gt, y_gt, 'b-', label='Original Path')
plt.plot(x_sim, y_sim, 'r--', label='Reconstructed Path (KSModel)')
plt.scatter([x_gt[0]], [y_gt[0]], c='g', marker='o', label='Start')
plt.scatter([x_gt[-1]], [y_gt[-1]], c='r', marker='o', label='Goal')
plt.legend()
plt.axis('equal')
plt.title('Trajectory & Obstacles')
plt.show()
