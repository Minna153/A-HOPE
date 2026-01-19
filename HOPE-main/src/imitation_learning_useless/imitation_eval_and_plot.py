import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from model.network import MultiObsEmbedding
from il_configs import IL_ACTOR_CONFIGS, IL_device
from shapely.geometry import LinearRing
from env.lidar_simulator import LidarSimlator
from env.astar_github.car import State
from env.astar_github.hybrid_a_star import hybrid_a_star_planning, MOTION_RESOLUTION
from env.astar_github.car import move
from configs import NUM_STEP, WHEEL_BASE

class ImitationActor(torch.nn.Module):
    def __init__(self, configs, model_path):
        super().__init__()
        self.net = MultiObsEmbedding(configs)
        self.load_state_dict(torch.load(model_path, map_location=IL_device))
        self.to(IL_device)
        self.eval()
    def forward(self, lidar, target):
        # 保证输入有batch维
        if len(np.shape(lidar)) == 1:
            lidar = lidar[None, :]
        if len(np.shape(target)) == 1:
            target = target[None, :]
        lidar_tensor = torch.as_tensor(lidar, dtype=torch.float32, device=IL_device)
        target_tensor = torch.as_tensor(target, dtype=torch.float32, device=IL_device)
        # 训练时在 ImitationActor 中将 target 转为相对量: [rel_x, rel_y, rel_yaw, goal_x, goal_y]
        rel_x = target_tensor[:, 3] - target_tensor[:, 0]
        rel_y = target_tensor[:, 4] - target_tensor[:, 1]
        rel_yaw = torch.zeros_like(target_tensor[:, 2])
        target_new = torch.stack([rel_x, rel_y, rel_yaw, target_tensor[:, 3], target_tensor[:, 4]], dim=1)
        x = {
            'lidar': lidar_tensor,
            'target': target_new
        }
        if hasattr(self.net, 'use_img') and self.net.use_img:
            img_shape = (lidar_tensor.shape[0], 3, 64, 64)
            x['img'] = torch.zeros(img_shape, dtype=torch.float32, device=lidar_tensor.device)
        out = self.net(x)
        return out.detach().cpu().numpy().reshape(-1)

def load_scene_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    lidar = np.array(data['lidar_obs_list'], dtype=np.float32)
    x = np.array(data['x_list'], dtype=np.float32)
    y = np.array(data['y_list'], dtype=np.float32)
    yaw = np.array(data['yaw_list'], dtype=np.float32)
    goal = np.array(data['goal'], dtype=np.float32)
    steer = np.array(data['steer_list'], dtype=np.float32)
    speed = np.array(data['speed_physical_list'], dtype=np.float32)
    target = np.tile(goal, (len(x), 1))
    target = np.concatenate([x[:,None], y[:,None], yaw[:,None], target], axis=1)
    target = target[:,:5]
    return lidar, target, x, y, yaw, steer, speed

def eval_and_plot(model_path, data_dir, out_dir=None):
    os.makedirs(out_dir, exist_ok=True) if out_dir else None
    model = ImitationActor(IL_ACTOR_CONFIGS, model_path)
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.json')]
    for file in files:
        # 如果是由 A* 保存的场景文件（path_data_*.json），使用该场景在环境中同时运行 actor 和 A*
        with open(file, 'r') as f:
            data = json.load(f)

        # 重建起点/终点/障碍物
        start = data.get('start')
        goal = data.get('goal')
        obst_coords = data.get('obstacles')
        # 如果文件本身包含 path（A*），使用之作为 astar 轨迹参考
        astar_x = data.get('x_list')
        astar_y = data.get('y_list')

        # 构造 shapely 障碍物
        obstacles = []
        if obst_coords:
            for coords in obst_coords:
                try:
                    lr = LinearRing(coords)
                    obstacles.append(lr)
                except Exception:
                    pass

        # 运行 actor 在该场景下的开环控制，使用 car.move 推进（与 A* 使用相同运动模型）
        lidar_sim = LidarSimlator()
        x, y, yaw = start[0], start[1], start[2]
        actor_traj_x, actor_traj_y, actor_traj_yaw = [x], [y], [yaw]

        max_steps = 400
        preds_history = []
        debug_info = {'file': os.path.basename(file), 'nan_step': None, 'preds': []}
        for step_i in range(max_steps):
            ego_state = State([x, y, yaw, 0, 0])
            lidar_obs = lidar_sim.get_observation(ego_state, [o for o in obstacles])
            target_vec = np.array([x, y, yaw, goal[0], goal[1]], dtype=np.float32)
            pred = model(lidar_obs[None, :], target_vec[None, :])
            pred = np.array(pred).reshape(-1)
            # 记录并检查非有限值
            debug_info['preds'].append(pred.tolist())
            if not np.all(np.isfinite(pred)):
                debug_info['nan_step'] = step_i
                # 替换非法值并继续（避免折线中断）
                pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=-1.0)
            # 裁剪输出到训练时的范围（tanh 输出已在 [-1,1]）
            pred = np.clip(pred, -1.0, 1.0)
            # 训练中 actor 的第一个输出表示行驶方向（sign），第二个输出用于训练时的简化积分
            # 为了在 car.move（真实运动学）中复现训练时的 yaw 更新，做反变换：
            # 训练中 dtheta_train = steer_pred * MOTION_RESOLUTION
            # car.move 的 dtheta = distance * tan(steer_angle) / L, distance=MOTION_RESOLUTION
            # 要使两者近似相等，取 tan(steer_angle) = steer_pred * L => steer_angle = arctan(steer_pred * L)
            speed_sign = 1.0 if float(pred[0]) >= 0.0 else -1.0
            pred_steer = float(pred[1])
            steer = float(np.arctan(pred_steer * float(WHEEL_BASE)))
            # 每步前进距离使用 MOTION_RESOLUTION（与 A* 相同）
            distance = speed_sign * float(MOTION_RESOLUTION)
            x, y, yaw = move(x, y, yaw, distance, steer)
            actor_traj_x.append(x)
            actor_traj_y.append(y)
            actor_traj_yaw.append(yaw)
            if np.hypot(x - goal[0], y - goal[1]) < 0.5:
                break

        # 若发现 NaN/Inf，保存调试信息
        if out_dir and debug_info.get('nan_step') is not None:
            dbg_path = os.path.join(out_dir, os.path.basename(file).replace('.json', '.debug.json'))
            try:
                with open(dbg_path, 'w') as _f:
                    json.dump(debug_info, _f, indent=2)
            except Exception:
                pass

        # 运行混合 A*（如果需要重新规划）
        ox, oy = [], []
        def _interp_edges(coords, resolution=0.2):
            for j in range(len(coords)-1):
                x0, y0 = coords[j]
                x1, y1 = coords[j+1]
                dist = np.hypot(x1-x0, y1-y0)
                num = max(int(dist//resolution), 1)
                for k in range(num+1):
                    t = k/num
                    ox.append(x0 + t*(x1-x0))
                    oy.append(y0 + t*(y1-y0))

        for coords in obst_coords or []:
            _interp_edges(coords, resolution=0.2)

        try:
            astar_path = hybrid_a_star_planning(start, goal, ox, oy, 0.5, np.deg2rad(10.0))
            astar_x_calc, astar_y_calc = list(astar_path.x_list), list(astar_path.y_list)
        except Exception:
            astar_x_calc, astar_y_calc = astar_x or [], astar_y or []

        # 绘图：A*（蓝） vs Actor（红）
        plt.figure(figsize=(8,6))
        if astar_x_calc and astar_y_calc:
            plt.plot(astar_x_calc, astar_y_calc, label='A* Traj', color='blue')
        elif astar_x and astar_y:
            plt.plot(astar_x, astar_y, label='A* Traj (from file)', color='blue')
        plt.plot(actor_traj_x, actor_traj_y, label='Actor Traj', color='red', linestyle='--')
        plt.scatter([start[0]], [start[1]], c='g', label='Start')
        plt.scatter([goal[0]], [goal[1]], c='m', label='Goal')
        plt.title(f"Trajectory: {os.path.basename(file)} | ActorSteps: {len(actor_traj_x)}")
        plt.legend()
        if out_dir:
            plt.savefig(os.path.join(out_dir, os.path.basename(file).replace('.json', '.png')))
        else:
            plt.show()
        plt.close()

if __name__ == '__main__':
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'imitation_actor.pt'))
    data_dir = os.path.join(os.path.dirname(__file__), 'output', 'run_1766465699')
    out_dir = os.path.join(os.path.dirname(__file__), 'eval_plot')
    eval_and_plot(model_path, data_dir, out_dir)
