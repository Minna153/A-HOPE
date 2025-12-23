import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from model.network import MultiObsEmbedding
from il_configs import IL_ACTOR_CONFIGS, IL_device

# ====== 数据集定义 ======
class ImitationDataset(Dataset):
    def __init__(self, file_list):
        self.samples = []
        for file in file_list:
            try:
                with open(file, 'r') as f:
                    data = json.load(f)
                lidar = np.array(data['lidar_obs_list'])
                x = np.array(data['x_list'])
                y = np.array(data['y_list'])
                yaw = np.array(data['yaw_list'])
                goal = np.array(data['goal'])
                steer = np.array(data['steer_list'])
                speed = np.array(data['speed_physical_list'])
            except Exception as e:
                print(f"[Error] File {file} load failed: {e}")
                continue
            n = min(len(x), len(y), len(yaw), len(lidar), len(steer), len(speed))
            if n == 0:
                print(f"[Warning] File {file} has no valid samples.")
                continue
            # 统一goal为3维（goal_x, goal_y, goal_yaw=0），只取前2维，忽略多余维度
            goal_pad = np.zeros(3, dtype=np.float32)
            goal_pad[0] = goal[0] if len(goal) > 0 else 0
            goal_pad[1] = goal[1] if len(goal) > 1 else 0
            goal_tile = np.tile(goal_pad, (n, 1))
            try:
                target = np.concatenate([x[:n,None], y[:n,None], yaw[:n,None], goal_tile], axis=1)
            except Exception as e:
                print(f"[Error] File {file} target concat failed: {e}")
                continue
            for i in range(n):
                try:
                    # 检查每个样本shape
                    if lidar[i].shape[0] == 0 or target[i].shape[0] < 5:
                        print(f"[Skip] File {file} sample {i} shape error: lidar={lidar[i].shape}, target={target[i].shape}")
                        continue
                    speed_sign = np.sign(speed[i]).astype(np.float32)
                    self.samples.append({
                        'lidar': lidar[i].astype(np.float32),
                        'target': target[i][:5].astype(np.float32),
                        'action': np.array([speed_sign, steer[i]], dtype=np.float32)
                    })
                except Exception as e:
                    print(f"[Skip] File {file} sample {i} error: {e}")
                    continue
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return sample['lidar'], sample['target'], sample['action']

# ====== 模型定义 ======
class ImitationActor(torch.nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.net = MultiObsEmbedding(configs)
    def forward(self, lidar, target):
        lidar_tensor = torch.as_tensor(lidar, dtype=torch.float32, device=IL_device)
        target_tensor = torch.as_tensor(target, dtype=torch.float32, device=IL_device)
        # target: [x, y, yaw, goal_x, goal_y]，转换为相对量
        rel_x = target_tensor[:,3] - target_tensor[:,0]
        rel_y = target_tensor[:,4] - target_tensor[:,1]
        rel_yaw = torch.zeros_like(target_tensor[:,2])  # 若有goal_yaw可加
        # 构造新的target: [rel_x, rel_y, rel_yaw, goal_x, goal_y]
        target_new = torch.stack([rel_x, rel_y, rel_yaw, target_tensor[:,3], target_tensor[:,4]], dim=1)
        x = {
            'lidar': lidar_tensor,
            'target': target_new
        }
        # 若网络需要img则补全，否则不传
        if hasattr(self.net, 'use_img') and self.net.use_img:
            img_shape = (lidar_tensor.shape[0], 3, 64, 64) if len(lidar_tensor.shape) > 1 else (1, 3, 64, 64)
            x['img'] = torch.zeros(img_shape, dtype=torch.float32, device=lidar_tensor.device)
        out = self.net(x)
        return out

# ====== 训练与验证主流程 ======
def train_and_eval(train_files, val_files, epochs=20, batch_size=128, lr=1e-3, save_path='imitation_actor.pt'):
    train_set = ImitationDataset(train_files)
    val_set = ImitationDataset(val_files)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    model = ImitationActor(IL_ACTOR_CONFIGS).to(IL_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse_loss = torch.nn.MSELoss()
    bce_loss = torch.nn.BCEWithLogitsLoss()
    best_val_loss = float('inf')
    lambda_sign = 2.0  # sign loss权重，可调
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for lidar, target, action in train_loader:
            optimizer.zero_grad()
            pred = model(lidar, target)
            # pred: [batch, 2], action: [batch, 2]
            pred_sign = pred[:,0]
            gt_sign = action[:,0]
            pred_steer = pred[:,1]
            gt_steer = action[:,1]
            # sign用BCE，steer用MSE
            sign_loss = bce_loss(pred_sign, ((gt_sign+1)/2).to(pred_sign.device))  # gt_sign: -1/1 -> 0/1
            steer_loss = mse_loss(pred_steer, gt_steer.to(pred_steer.device))
            # 终点loss：预测轨迹终点与目标点距离
            # 轨迹积分
            batch_size = lidar.shape[0]
            x0 = np.zeros(batch_size)
            y0 = np.zeros(batch_size)
            yaw0 = np.zeros(batch_size)
            x_pred = x0.copy()
            y_pred = y0.copy()
            yaw_pred = yaw0.copy()
            for t in range(20): # 20步积分
                speed_sign_t = torch.sign(pred_sign).detach().cpu().numpy()
                steer_t = pred_steer.detach().cpu().numpy()
                x_pred += speed_sign_t * 0.1 * np.cos(yaw_pred)
                y_pred += speed_sign_t * 0.1 * np.sin(yaw_pred)
                yaw_pred += steer_t * 0.1
            # 目标点为target[0:2]（相对量，实际为0）
            end_loss = torch.mean(torch.from_numpy((x_pred**2 + y_pred**2)).to(pred_steer.device))
            # loss加权
            loss = end_loss + steer_loss + lambda_sign * sign_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(lidar)
        train_loss /= len(train_set)
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for lidar, target, action in val_loader:
                pred = model(lidar, target)
                pred_sign = pred[:,0]
                gt_sign = action[:,0]
                pred_steer = pred[:,1]
                gt_steer = action[:,1]
                sign_loss = bce_loss(pred_sign, ((gt_sign+1)/2).to(pred_sign.device))
                steer_loss = mse_loss(pred_steer, gt_steer.to(pred_steer.device))
                # 终点loss
                batch_size = lidar.shape[0]
                x0 = np.zeros(batch_size)
                y0 = np.zeros(batch_size)
                yaw0 = np.zeros(batch_size)
                x_pred = x0.copy()
                y_pred = y0.copy()
                yaw_pred = yaw0.copy()
                for t in range(20):
                    speed_sign_t = torch.sign(pred_sign).detach().cpu().numpy()
                    steer_t = pred_steer.detach().cpu().numpy()
                    x_pred += speed_sign_t * 0.1 * np.cos(yaw_pred)
                    y_pred += speed_sign_t * 0.1 * np.sin(yaw_pred)
                    yaw_pred += steer_t * 0.1
                end_loss = torch.mean(torch.from_numpy((x_pred**2 + y_pred**2)).to(pred_steer.device))
                loss = end_loss + steer_loss + lambda_sign * sign_loss
                val_loss += loss.item() * len(lidar)
        val_loss /= len(val_set)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved to {save_path}")
    print("Training finished.")
    # 验证效果
    model.load_state_dict(torch.load(save_path))
    model.eval()
    with torch.no_grad():
        val_loss = 0
        for lidar, target, action in val_loader:
            pred = model(lidar, target)
            pred_sign = pred[:,0]
            gt_sign = action[:,0]
            pred_steer = pred[:,1]
            gt_steer = action[:,1]
            sign_loss = bce_loss(pred_sign, ((gt_sign+1)/2).to(pred_sign.device))
            steer_loss = mse_loss(pred_steer, gt_steer.to(pred_steer.device))
            loss = steer_loss + lambda_sign * sign_loss
            val_loss += loss.item() * len(lidar)
        val_loss /= len(val_set)
        print(f"Final Validation Loss: {val_loss:.6f}")

if __name__ == '__main__':
    # 自动分割数据集
    data_dir = os.path.join(os.path.dirname(__file__), 'output', 'run_1766469447')
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.json')]
    np.random.seed(42)
    np.random.shuffle(files)
    split = int(0.75 * len(files))
    train_files = files[:split]
    val_files = files[split:]
    train_and_eval(train_files, val_files, epochs=20, batch_size=128, lr=1e-3, save_path='imitation_actor.pt')
