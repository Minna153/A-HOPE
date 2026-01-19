import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from model.network import MultiObsEmbedding
from configs import IL_ACTOR_CONFIGS, device

class ImitationDataset(Dataset):
    def __init__(self, file_list):
        self.samples = []
        for file in file_list:
            with open(file, 'r') as f:
                data = json.load(f)
            lidar = np.array(data['lidar_obs_list'])
            x = np.array(data['x_list'])
            y = np.array(data['y_list'])
            yaw = np.array(data['yaw_list'])
            goal = np.array(data['goal'])
            steer = np.array(data['steer_list'])
            speed = np.array(data['speed_physical_list'])
            n = min(len(x), len(y), len(yaw), len(lidar), len(steer), len(speed))
            if n == 0:
                print(f"[Warning] File {file} has no valid samples.")
                continue
            if not (len(x)==len(y)==len(yaw)==len(lidar)==len(steer)==len(speed)):
                print(f"[Warning] File {file} inconsistent lens: x={len(x)}, y={len(y)}, yaw={len(yaw)}, lidar={len(lidar)}, steer={len(steer)}, speed={len(speed)}. Use n={n}")
            target = np.tile(goal, (n, 1))
            target = np.concatenate([x[:n,None], y[:n,None], yaw[:n,None], target], axis=1)
            for i in range(n):
                self.samples.append({
                    'lidar': lidar[i].astype(np.float32),
                    'target': target[i][:5].astype(np.float32),
                    'action': np.array([speed[i], steer[i]], dtype=np.float32)
                })
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return sample['lidar'], sample['target'], sample['action']

class ImitationActor(torch.nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.net = MultiObsEmbedding(configs)
    def forward(self, lidar, target):
        # lidar: (B, LIDAR_NUM) or (LIDAR_NUM,)
        # target: (B, 5) or (5,)
        lidar_tensor = torch.as_tensor(lidar, dtype=torch.float32, device=device)
        target_tensor = torch.as_tensor(target, dtype=torch.float32, device=device)
        x = {
            'lidar': lidar_tensor,
            'target': target_tensor
        }
        # 若网络需要img则补全，否则不传
        if hasattr(self.net, 'use_img') and self.net.use_img:
            img_shape = (lidar_tensor.shape[0], 3, 64, 64) if len(lidar_tensor.shape) > 1 else (1, 3, 64, 64)
            x['img'] = torch.zeros(img_shape, dtype=torch.float32, device=lidar_tensor.device)
        out = self.net(x)
        return out

def train_and_eval(train_files, val_files, epochs=20, batch_size=128, lr=1e-3, save_path='imitation_actor.pt'):
    train_set = ImitationDataset(train_files)
    val_set = ImitationDataset(val_files)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    model = ImitationActor(IL_ACTOR_CONFIGS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    best_val_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for lidar, target, action in train_loader:
            optimizer.zero_grad()
            pred = model(lidar, target)
            loss = loss_fn(pred, action.to(device))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(lidar)
        train_loss /= len(train_set)
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for lidar, target, action in val_loader:
                pred = model(lidar, target)
                loss = loss_fn(pred, action.to(device))
                val_loss += loss.item() * len(lidar)
        val_loss /= len(val_set)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"Best model saved to {save_path}")
    print("Training finished.")
    model.load_state_dict(torch.load(save_path))
    model.eval()
    with torch.no_grad():
        val_loss = 0
        for lidar, target, action in val_loader:
            pred = model(lidar, target)
            loss = loss_fn(pred, action.to(device))
            val_loss += loss.item() * len(lidar)
        val_loss /= len(val_set)
        print(f"Final Validation Loss: {val_loss:.6f}")

if __name__ == '__main__':
    data_dir = os.path.join(os.path.dirname(__file__), 'output', 'run_1766469447')
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.json')]
    np.random.seed(42)
    np.random.shuffle(files)
    split = int(0.75 * len(files))
    train_files = files[:split]
    val_files = files[split:]
    train_and_eval(train_files, val_files, epochs=20, batch_size=128, lr=1e-3, save_path='imitation_actor.pt')
