import os
import sys

# 获取当前文件所在目录的父目录
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, "..")  # 将 src 目录添加到路径

if src_path not in sys.path:
    sys.path.insert(0, src_path)

print("Updated sys.path:", sys.path)

import pickle
import numpy as np
from parking_map_dlp import ParkingMapDLP
from astar_github.hybrid_a_star import hybrid_a_star_planning

# 初始化 ParkingMapDLP
dlp_map = ParkingMapDLP()

# 数据集列表
datasets = []

# 生成数据集
for i in range(100):  # 假设生成 100 个样本
    # 获取随机场景
    start_state = dlp_map.reset()
    dest_state = dlp_map.dest
    obstacles = dlp_map.obstacles

    # 提取起点和终点
    start = [start_state.loc.x, start_state.loc.y, start_state.heading]
    goal = [dest_state.loc.x, dest_state.loc.y, dest_state.heading]

    # 随机调整起点
    start[0] += np.random.uniform(-1, 1)
    start[1] += np.random.uniform(-1, 1)
    start[2] += np.random.uniform(-np.pi / 6, np.pi / 6)

    # 提取障碍物
    ox, oy = [], []
    for obs in obstacles:
        coords = np.array(obs.shape.coords)
        ox.extend(coords[:, 0])
        oy.extend(coords[:, 1])

    # 调用混合 A* 算法
    xy_resolution = 2.0
    yaw_resolution = np.deg2rad(15.0)
    path = hybrid_a_star_planning(start, goal, ox, oy, xy_resolution, yaw_resolution)

    # 保存数据
    dataset = {
        "start": start,
        "goal": goal,
        "path": {
            "x": path.x_list,
            "y": path.y_list,
            "yaw": path.yaw_list,
            "directions": path.direction_list,
        },
        "obstacles": {
            "ox": ox,
            "oy": oy,
        }
    }
    datasets.append(dataset)

# 存储数据集
with open("dataset.pkl", "wb") as f:
    pickle.dump(datasets, f)

print("数据集已生成并保存到 dataset.pkl")