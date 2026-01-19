import os
import json
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LinearRing
from env.vehicle import State
from env.astar_github.hybrid_a_star import hybrid_a_star_planning
from configs import *

# 读取指定的场景json文件
def load_scene(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    start = data['start']
    goal = data['goal']
    obstacles = data['obstacles']
    map_level = data.get('map_level', 'Unknown')
    return start, goal, obstacles, map_level

# 将障碍物点集还原为ox, oy
# 这里障碍物是多边形点集的列表，需全部展开

def obstacles_to_ox_oy(obstacles, resolution=0.2):
    ox, oy = [], []
    for poly in obstacles:
        n = len(poly)
        for j in range(n - 1):
            x0, y0 = poly[j]
            x1, y1 = poly[j + 1]
            dist = np.hypot(x1 - x0, y1 - y0)
            num = max(int(dist // resolution), 1)
            for k in range(num + 1):
                t = k / num
                ox.append(x0 + t * (x1 - x0))
                oy.append(y0 + t * (y1 - y0))
    return ox, oy

# 可视化场景和路径
def visualize_scene(start, goal, obstacles, path=None):
    plt.figure(figsize=(10, 10))
    plt.axis("equal")
    plt.plot(start[0], start[1], "go", label="Start")
    plt.plot(goal[0], goal[1], "ro", label="Goal")
    for poly in obstacles:
        coords = np.array(poly)
        plt.fill(coords[:, 0], coords[:, 1], "gray", alpha=0.7)
    if path and hasattr(path, 'x_list') and hasattr(path, 'y_list'):
        plt.plot(path.x_list, path.y_list, "b-", label="Path")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    # 指定你的json路径
    json_path = os.path.join("output", "run_1768809190", "path_data_2.json")
    start, goal, obstacles, map_level = load_scene(json_path)
    ox, oy = obstacles_to_ox_oy(obstacles, resolution=0.2)
    print(f"Start: {start}\nGoal: {goal}\n障碍物数量: {len(obstacles)}\nMap Level: {map_level}")
    # 调用混合A*
    xy_resolution = 1.0
    yaw_resolution = np.deg2rad(5.0)
    path = hybrid_a_star_planning(start, goal, ox, oy, xy_resolution, yaw_resolution)
    # 可视化
    visualize_scene(start, goal, obstacles, path)
    # 打印路径信息
    if path and hasattr(path, 'x_list') and len(path.x_list) > 0:
        print(f"路径点数: {len(path.x_list)}")
    else:
        print("未找到可行路径！")
