import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import LinearRing
from env.parking_map_normal import ParkingMapNormal
from env.parking_map_dlp import ParkingMapDLP
from env.vehicle import State
from env.map_base import Area
from env.astar_github.hybrid_a_star import hybrid_a_star_planning
import pickle

# 添加 src 目录到 sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(current_dir, "..")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

def visualize_scene(start, goal, obstacles, path=None):
    """
    可视化场景和路径
    """
    plt.figure(figsize=(10, 10))
    plt.axis("equal")

    # 绘制起点和终点
    plt.plot(start[0], start[1], "go", label="Start")
    plt.plot(goal[0], goal[1], "ro", label="Goal")

    # 绘制障碍物
    for obs in obstacles:
        coords = np.array(obs.shape.coords)
        plt.fill(coords[:, 0], coords[:, 1], "gray", alpha=0.7)

    # 绘制路径
    if path:
        plt.plot(path.x_list, path.y_list, "b-", label="Path")

    plt.legend()
    plt.show()

def save_path_data(path, save_dir="output"):
    """
    保存路径数据到文件
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, "path_data.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(path, f)
    print(f"路径数据已保存到 {save_path}")

def save_scene_image(start, goal, obstacles, path, save_dir="output", index=0):
    """
    保存场景图片到指定目录，并在路径点上绘制车辆方框（无填充，仅蓝色边框）
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    plt.figure(figsize=(10, 10))
    plt.axis("equal")

    # 绘制起点和终点
    plt.plot(start[0], start[1], "go", label="Start")
    plt.plot(goal[0], goal[1], "ro", label="Goal")

    # 绘制障碍物
    for obs in obstacles:
        coords = np.array(obs.shape.coords)
        plt.fill(coords[:, 0], coords[:, 1], "gray", alpha=0.7)

    # 绘制路径
    if path:
        plt.plot(path.x_list, path.y_list, "b-", label="Path")

        # 在路径点上绘制车辆方框（无填充）
        for x, y, yaw in zip(path.x_list, path.y_list, path.yaw_list):
            vehicle_box = State([x, y, yaw]).create_box()
            coords = np.array(vehicle_box.coords)
            plt.plot(coords[:, 0], coords[:, 1], "pink", linewidth=0.25)  # 修改为粉色边框

        # 在终点绘制车辆方框（蓝色边框，线宽0.5）
        goal_box = State([goal[0], goal[1], 0]).create_box()
        goal_coords = np.array(goal_box.coords)
        plt.plot(goal_coords[:, 0], goal_coords[:, 1], "b-", linewidth=0.5)

    plt.legend()
    image_path = os.path.join(save_dir, f"scene_{index}.png")
    plt.savefig(image_path)
    plt.close()
    print(f"场景图片已保存到 {image_path}")

def generate_scene_and_plan(map_type="normal", map_level="Normal", save_dir="output", num_scenes=100):
    """
    生成场景并调用混合 A* 算法进行路径规划，保存数据和图片
    """
    for i in range(num_scenes):
        # 初始化场景生成器
        if map_type == "normal":
            scene_generator = ParkingMapNormal(map_level=map_level)
        elif map_type == "dlp":
            scene_generator = ParkingMapDLP()
        else:
            raise ValueError("Invalid map_type. Choose 'normal' or 'dlp'.")

        # 生成场景
        start_state = scene_generator.reset()
        goal_state = scene_generator.dest
        obstacles = scene_generator.obstacles

        # 提取起点、终点和障碍物数据
        start = [start_state.loc.x, start_state.loc.y, start_state.heading]
        goal = [goal_state.loc.x, goal_state.loc.y, goal_state.heading]
        ox, oy = [], []
        for obs in obstacles:
            coords = np.array(obs.shape.coords)
            ox.extend(coords[:, 0])
            oy.extend(coords[:, 1])

        # 调用混合 A* 算法
        xy_resolution = 2.0
        yaw_resolution = np.deg2rad(15.0)
        path = hybrid_a_star_planning(start, goal, ox, oy, xy_resolution, yaw_resolution)

        # 打印障碍物信息
        print(f"障碍物数量: {len(obstacles)}")
        for i, obs in enumerate(obstacles):
            coords = np.array(obs.shape.coords)
            print(f"障碍物 {i + 1}: {coords}")

        # 打印路径数据
        print("路径数据:")
        print(f"x_list: {path.x_list}")
        print(f"y_list: {path.y_list}")
        print(f"yaw_list: {path.yaw_list}")
        print(f"direction_list: {path.direction_list}")
        print(f"cost: {path.cost}")

        # 保存路径数据
        save_path_data(path, save_dir=save_dir)

        # 保存场景图片
        save_scene_image(start, goal, obstacles, path, save_dir=save_dir, index=i)

if __name__ == "__main__":
    # 生成100组场景并规划路径
    generate_scene_and_plan(map_type="normal", map_level="Normal", save_dir="output", num_scenes=3)