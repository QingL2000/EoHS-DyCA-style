import pickle
import numpy as np
import matplotlib.pyplot as plt
from pyvrp import Model
from pyvrp.plotting import plot_coordinates
from pyvrp.stop import MaxRuntime

training_dataset_path_list = ['data_cvrp_10_150_256.pkl',
                              'data_cvrp_10_150_256_withbaseline.pkl',
                              'cvrp_clustered_cap50_n50_num20_train.pkl',
                              # 'baseline_results_pyvrp.pkl'

                              ]

loaded_datasets = []
for dataset in training_dataset_path_list:
    loaded_dataset_one = pickle.load(open(dataset, 'rb'))
    loaded_datasets.extend(loaded_dataset_one)
    print(f"load dataset from {dataset}")

# 取第一个实例
one_instance = loaded_datasets[0]

# 2. 数据预处理
# instance format: (coordinates, distances, demands, capacity)
coordinates_raw = one_instance[0]
demands_raw = one_instance[2]
capacity_raw = one_instance[3]  # 别忘了从数据中读取 capacity

# 缩放坐标 (Float -> Int)
SCALING = 1000
COORDS = (coordinates_raw * SCALING).astype(int)
DEMANDS = demands_raw

# 3. 构建模型
m = Model()

# 添加车辆类型
# 注意：这里最好使用数据中真实的 capacity，而不是写死 50
# 同样需要转为原生 int
real_capacity = int(capacity_raw)
m.add_vehicle_type(num_available=len(COORDS), capacity=real_capacity)

# 添加 Depot
# 必须使用 int() 转换 numpy 类型
depot = m.add_depot(x=int(COORDS[0][0]), y=int(COORDS[0][1]))

# 添加 Clients
clients = []
for idx in range(1, len(COORDS)):
    # === 关键修改 ===
    # 使用 int() 强制转换 numpy 数据类型为 python 原生 int
    cx = int(COORDS[idx][0])
    cy = int(COORDS[idx][1])
    cdemand = int(DEMANDS[idx])

    # 这样 PyVRP 就能正确识别 cdemand 是整数，并自动处理
    clients.append(m.add_client(x=cx, y=cy, delivery=cdemand))

# 4. 计算距离矩阵 (Manhattan)
# PyVRP 现在的版本通常不需要手动 add_edge，可以直接通过 distance_matrix 设置
# 但如果你想手动加也没问题，只是效率较低。
# 为了代码跑通，我们保持你的逻辑，但建议只添加必要的边或使用 PyVRP 的 matrix loader
# 这里的 frm.x 和 to.x 是 float/int，可以直接计算
for frm in m.locations:
    for to in m.locations:
        # 注意：这里计算的是 scaled 后的整数距离
        dist = abs(frm.x - to.x) + abs(frm.y - to.y)
        m.add_edge(frm, to, distance=dist)

# 5. 可视化与求解
_, ax = plt.subplots(figsize=(8, 8))
plot_coordinates(m.data(), ax=ax)
plt.show()  # 确保显示图片

print("Start solving...")
# 这里的 display=True 会在控制台打印进度
res = m.solve(stop=MaxRuntime(1), display=True)

print(f"Cost: {res.cost() / SCALING}")  # 还原真实 Cost
print(res)