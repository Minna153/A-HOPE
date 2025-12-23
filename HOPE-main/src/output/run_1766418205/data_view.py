pkl_path = r'HOPE-main\\HOPE-main\\src\\output\\run_1766418205\\path_data_0.pkl'
import pickle
import os

# 自动获取当前脚本所在目录，拼接pkl文件绝对路径
cur_dir = os.path.dirname(os.path.abspath(__file__))
pkl_path = os.path.join(cur_dir, 'path_data_0.pkl')
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

print(data.keys())  # 查看包含哪些字段
print(data['x_list'])  # 例如查看轨迹x坐标
print(data['steer_list'])  # 查看steer序列