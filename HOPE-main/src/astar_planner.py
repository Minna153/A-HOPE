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

from configs import *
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

from env.vehicle import KSModel, State

def extract_steer_speed_from_path(path, initial_state, wheel_base, step_len, delta_t=1.0):
    """
    根据轨迹点序列，反推每一步的steer和两种速度：
    - speed_physical: 真实物理速度（米/秒）
    - speed_relative: 单位步长下的相对速度（无量纲）
    """
    steer_list, speed_physical_list, speed_relative_list = [], [], []
    x0, y0, yaw0 = initial_state
    for x, y, yaw in zip(path.x_list[1:], path.y_list[1:], path.yaw_list[1:]):
        dx = x - x0
        dy = y - y0
        ds = np.hypot(dx, dy)
        dtheta = yaw - yaw0
        # 判断前进/倒退：与当前yaw夹角小于90度为前进，否则为倒退
        direction = 1.0 if np.cos(yaw0) * dx + np.sin(yaw0) * dy >= 0 else -1.0
        ds_signed = ds * direction
        speed_physical = ds_signed / delta_t if delta_t != 0 else ds_signed
        speed_relative = ds_signed / step_len if step_len != 0 else ds_signed
        steer = np.arctan2(dtheta * wheel_base, ds_signed) if ds_signed != 0 else 0
        steer_list.append(steer)
        speed_physical_list.append(speed_physical)
        speed_relative_list.append(speed_relative)
        x0, y0, yaw0 = x, y, yaw
    return steer_list, speed_physical_list, speed_relative_list

def save_path_data(path, start, goal, obstacles, map_level, save_dir="output", index=0):
    """
    保存完整环境和轨迹数据到文件
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    save_path = os.path.join(save_dir, f"path_data_{index}.pkl")
    obs_coords = [np.array(obs.shape.coords) for obs in obstacles]
    # 轨迹转为steer/speed（纯几何反解）
    steer_list, speed_physical_list, speed_relative_list = extract_steer_speed_from_path(path, start, WHEEL_BASE, STEP_LENGTH)
    # === 计算每个轨迹点的雷达观测 ===
    try:
        from env.lidar_simulator import LidarSimlator
    except ImportError:
        from env.lidar_simulator import LidarSimlator
    lidar = LidarSimlator()
    # 只传递shapely对象给雷达仿真
    lidar_obstacles = [obs.shape for obs in obstacles]
    lidar_obs_list = []
    for x, y, yaw in zip(path.x_list, path.y_list, path.yaw_list):
        state = State([x, y, yaw])
        obs = lidar.get_observation(state, lidar_obstacles)
        lidar_obs_list.append(obs.tolist())

    data = {
        "path": path,
        "start": start,
        "goal": goal,
        "obstacles": obs_coords,
        "map_level": map_level,
        "x_list": path.x_list,
        "y_list": path.y_list,
        "yaw_list": path.yaw_list,
        "steer_list": steer_list,
        "speed_physical_list": speed_physical_list,
        "speed_relative_list": speed_relative_list,
        "lidar_obs_list": lidar_obs_list,
    }
    # 保存pkl
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    print(f"路径数据已保存到 {save_path}")

    # 保存json
    import json
    json_data = {
        "start": list(start),
        "goal": list(goal),
        "obstacles": [c.tolist() for c in obs_coords],
        "map_level": map_level,
        "x_list": list(path.x_list),
        "y_list": list(path.y_list),
        "yaw_list": list(path.yaw_list),
        "steer_list": list(steer_list),
        "speed_physical_list": list(speed_physical_list),
        "speed_relative_list": list(speed_relative_list),
        "lidar_obs_list": lidar_obs_list,
    }
    json_path = os.path.join(save_dir, f"path_data_{index}.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"路径数据已保存到 {json_path}")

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

        # 在终点绘制车辆方框（蓝色边框，线宽0.5，使用真实朝向）
        goal_box = State([goal[0], goal[1], goal[2]]).create_box()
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
    import time
    import random
    run_id = int(time.time())
    save_dir = os.path.join(save_dir, f"run_{run_id}")
    for i in range(num_scenes):
        np.random.seed(i + run_id)
        random.seed(i + run_id)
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
        # 对每个障碍物多边形的每条边进行插值，生成更密集的障碍点
        def interpolate_polygon_edges(coords, resolution=0.2):
            n = len(coords)
            for j in range(n - 1):
                x0, y0 = coords[j]
                x1, y1 = coords[j + 1]
                dist = np.hypot(x1 - x0, y1 - y0)
                num = max(int(dist // resolution), 1)
                for k in range(num + 1):
                    t = k / num
                    ox.append(x0 + t * (x1 - x0))
                    oy.append(y0 + t * (y1 - y0))

        for obs in obstacles:
            coords = np.array(obs.shape.coords)
            interpolate_polygon_edges(coords, resolution=0.2)

        # 构造KSModel实例，传递给混合A*算法，实现动力学一致性
        ks_model = KSModel(WHEEL_BASE, STEP_LENGTH, NUM_STEP, VALID_SPEED, VALID_STEER)
        xy_resolution = 2.0
        yaw_resolution = np.deg2rad(15.0)
        path = hybrid_a_star_planning(start, goal, ox, oy, xy_resolution, yaw_resolution)

        # 打印障碍物信息
        print(f"障碍物数量: {len(obstacles)}")
        for idx, obs in enumerate(obstacles):
            coords = np.array(obs.shape.coords)
            print(f"障碍物 {idx + 1}: {coords}")

        # 保存路径和环境数据
        save_path_data(path, start, goal, obstacles, map_level, save_dir=save_dir, index=i)

        # 保存场景图片
        save_scene_image(start, goal, obstacles, path, save_dir=save_dir, index=i)

if __name__ == "__main__":
    # 生成100组场景并规划路径
    generate_scene_and_plan(map_type="normal", map_level="Normal", save_dir="output", num_scenes=100)