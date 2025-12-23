import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from model.network import MultiObsEmbedding
from il_configs import IL_ACTOR_CONFIGS, IL_device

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
        x = {
            'lidar': lidar_tensor,
            'target': target_tensor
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
        lidar, target, x_gt, y_gt, yaw_gt, steer_gt, speed_gt = load_scene_data(file)
        pred_actions = []
        for i in range(len(lidar)):
            pred = model(lidar[i][None, :], target[i][None, :])
            pred_actions.append(pred)
        pred_actions = np.array(pred_actions)
        plt.figure(figsize=(8,6))
        plt.plot(x_gt, y_gt, label='GT Traj', color='blue')
        # 首步方向决定全局方向
        gt_sign = np.sign(speed_gt[0]) if len(speed_gt) > 0 else 1.0
        pred_sign_first = np.sign(pred_actions[0,0]) if len(pred_actions) > 0 else 1.0
        sign_flip = 1.0
        if pred_sign_first != gt_sign:
            sign_flip = -1.0
        x_pred, y_pred, yaw_pred = [x_gt[0]], [y_gt[0]], [yaw_gt[0]]
        for i in range(len(pred_actions)):
            speed_sign, steer = pred_actions[i]
            speed_sign = speed_sign * sign_flip
            step_len = 0.1
            x_new = x_pred[-1] + speed_sign * step_len * np.cos(yaw_pred[-1])
            y_new = y_pred[-1] + speed_sign * step_len * np.sin(yaw_pred[-1])
            yaw_new = yaw_pred[-1] + steer * step_len
            x_pred.append(x_new)
            y_pred.append(y_new)
            yaw_pred.append(yaw_new)
        plt.plot(x_pred, y_pred, label='Pred Traj', color='red', linestyle='--')
        # 统计首步方向是否错误
        wrong_dir = int(sign_flip == -1.0)
        # 统计终点误差
        end_dist = np.linalg.norm([x_pred[-1]-x_gt[-1], y_pred[-1]-y_gt[-1]])
        plt.title(f"Trajectory: {os.path.basename(file)} | WrongDir: {wrong_dir} | EndDist: {end_dist:.2f}")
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
