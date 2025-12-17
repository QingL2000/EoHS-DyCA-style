import numpy as np
import pickle as pkl
import multiprocessing
import time
import warnings
import math
from pyvrp import Model
from pyvrp.stop import MaxIterations


# ==========================================
# 1. 核心求解器
# ==========================================
def solve_cvrp_pyvrp(coords, demands, capacity):
    """
    使用 PyVRP 求解 CVRP 获得 Baseline。
    """
    # 1. 坐标缩放与类型转换 (PyVRP 需要整数坐标)
    scale = 1000
    int_coords = (coords * scale).astype(int)

    m = Model()

    # 2. 添加节点 (Depot + Clients)
    locations = []

    # 添加 Depot
    depot = m.add_depot(
        x=int(int_coords[0][0]),
        y=int(int_coords[0][1])
    )
    locations.append(depot)

    # 添加 Clients (demands[0] 是 depot，跳过)
    for i in range(1, len(coords)):
        client = m.add_client(
            x=int(int_coords[i][0]),
            y=int(int_coords[i][1]),
            delivery=int(demands[i])
        )
        locations.append(client)

    # 3. 添加边 (Edges) 与 距离
    n_locs = len(locations)
    for i in range(n_locs):
        for j in range(n_locs):
            if i == j:
                dist = 0
            else:
                ix, iy = int_coords[i]
                jx, jy = int_coords[j]
                dist = int(math.sqrt((ix - jx) ** 2 + (iy - jy) ** 2))

            m.add_edge(locations[i], locations[j], distance=dist)

    # 4. 添加车辆 (Capacity 由外部传入)
    m.add_vehicle_type(capacity=int(capacity), num_available=2 * len(coords))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 求解
            res = m.solve(stop=MaxIterations(3000), display=False)

        if res.is_feasible():
            return res.cost() / scale
        else:
            return None

    except Exception as e:
        print(f"  [Error] Solver failed: {e}")
        return None


# ==========================================
# 2. 独立 Worker 函数
# ==========================================
def worker_process_instance(args):
    """
    独立的顶层函数，负责生成数据并调用求解器。
    接收确定的 capacity (int)。
    """
    idx, dist_type, n_cities, seed, capacity = args

    # 设置局部随机种子
    np.random.seed(seed)

    # --- 数据生成逻辑 ---
    def get_uniform_coords(n):
        return np.random.rand(n + 1, 2)

    def get_clustered_coords(n, n_clusters=3, std=0.06):
        depot = 0.5 + np.random.normal(0, 0.1, (1, 2))
        centers = np.random.rand(n_clusters, 2)
        customers = []
        points_per_cluster = n // n_clusters
        for i in range(n_clusters):
            count = points_per_cluster if i < n_clusters - 1 else n - (n_clusters - 1) * points_per_cluster
            cluster_coords = centers[i] + np.random.normal(0, std, (count, 2))
            customers.append(cluster_coords)
        customers = np.concatenate(customers, axis=0)
        coords = np.concatenate([depot, customers], axis=0)
        return np.clip(coords, 0.0, 1.0)

    def get_small_demands(n):
        demands = np.random.randint(1, 10, size=n + 1)
        demands[0] = 0
        return demands

    def get_heavy_demands(n, cap):
        # 根据实际 capacity 动态调整需求
        low = int(cap * 0.4)
        high = int(cap * 0.7)
        low = max(1, low)
        high = max(low + 1, high)
        demands = np.random.randint(low, high + 1, size=n + 1)
        demands[0] = 0
        return demands

    # --- 根据类型生成 ---
    if dist_type == 'Standard':
        coords = get_uniform_coords(n_cities)
        demands = get_small_demands(n_cities)
    elif dist_type == 'Clustered':
        n_c = np.random.randint(3, 6)
        coords = get_clustered_coords(n_cities, n_clusters=n_c)
        demands = get_small_demands(n_cities)
    elif dist_type == 'Heavy':
        coords = get_uniform_coords(n_cities)
        demands = get_heavy_demands(n_cities, capacity)
    else:
        coords = get_uniform_coords(n_cities)
        demands = get_small_demands(n_cities)

    distances = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis, :, :], axis=2)

    # 调用求解器 (传入具体的 capacity)
    cost = solve_cvrp_pyvrp(coords, demands, capacity)

    return {
        'coordinates': coords,
        'demands': demands,
        'capacity': capacity,
        'distances': distances,
        'type': dist_type,
        'n_cities': n_cities,
        'label': cost
    }


# ==========================================
# 3. Generator 类 (核心修改处)
# ==========================================
class CVRPGenerator:
    def __init__(self, n_instance, n_cities_range, capacity, mode='mixed', seed_offset=0):
        self.n_instance = n_instance
        self.n_cities_range = n_cities_range
        self.capacity = capacity  # 可以是 int，也可以是 (min_cap, max_cap)
        self.mode = mode.lower()
        self.seed_offset = seed_offset

    def generate_instances(self, n_processes=None):
        if n_processes is None:
            n_processes = max(1, multiprocessing.cpu_count() // 4)

        np.random.seed(2025 + self.seed_offset)

        # 确定每个实例的分布类型
        if self.mode == 'mixed':
            n_each = self.n_instance // 3
            types = ['Standard'] * n_each + ['Clustered'] * n_each + ['Heavy'] * (self.n_instance - 2 * n_each)
            np.random.shuffle(types)
        elif self.mode == 'uniform':
            types = ['Standard'] * self.n_instance
        elif self.mode == 'clustered':
            types = ['Clustered'] * self.n_instance
        elif self.mode == 'heavy':
            types = ['Heavy'] * self.n_instance
        else:
            raise ValueError("Invalid mode")

        tasks = []
        for i, dist_type in enumerate(types):
            current_seed = self.seed_offset + i

            # --- 1. 处理节点数范围 (N Range) ---
            if isinstance(self.n_cities_range, int):
                n_c = self.n_cities_range
            else:
                n_c = np.random.randint(self.n_cities_range[0], self.n_cities_range[1] + 1)

            # --- 2. 处理 Capacity 范围 (Cap Range) ---
            if isinstance(self.capacity, int):
                current_cap = self.capacity
            else:
                # 如果是 tuple/list，则采样
                current_cap = np.random.randint(self.capacity[0], self.capacity[1] + 1)

            tasks.append((i, dist_type, n_c, current_seed, current_cap))

        print(f"   >>> Spawning {n_processes} processes for {self.n_instance} instances...")

        # 并行执行
        results = []
        with multiprocessing.Pool(processes=n_processes) as pool:
            results = pool.map(worker_process_instance, tasks, chunksize=1)

        dataset = {}
        valid_count = 0
        for i, res in enumerate(results):
            if res['label'] is not None:
                dataset[f'instance_{i}'] = res
                valid_count += 1
            else:
                print(f"   [Warning] Instance {i} failed to solve and was skipped.")

        print(f"   >>> Generated {valid_count}/{self.n_instance} valid instances.")
        return dataset


def save_dataset(data, filename):
    print(f"   >>> Saving to {filename} ...")
    with open(filename, 'wb') as f:
        pkl.dump(data, f)


# ==========================================
# 4. 主程序入口 (文件命名支持范围)
# ==========================================
if __name__ == '__main__':
    multiprocessing.freeze_support()

    # 在这里配置你的任务
    # cap 可以是整数，也可以是范围 (min, max)
    TASKS = [
        # --- Group 1: Baseline (N=50, Cap=50) ---
        {'n': (30, 60), 'cap': (30, 60), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'n': (30, 60), 'cap': (30, 60), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'n': (30, 60), 'cap': (30, 60), 'mode': 'heavy', 'train': 20, 'test': 10},

        # --- Group 2: Scale Up (N=100, Cap=50) ---
        {'n': (80, 120), 'cap': (30, 60), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'n': (80, 120), 'cap': (30, 60), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'n': (80, 120), 'cap': (30, 60), 'mode': 'heavy', 'train': 20, 'test': 10},

        # --- Group 3: Large Scale (N=200, Cap=50) ---
        {'n': (180, 200), 'cap': (30, 60), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'n': (180, 200), 'cap': (30, 60), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'n': (180, 200), 'cap': (30, 60), 'mode': 'heavy', 'train': 20, 'test': 10},

        # --- Group 4: High Capacity (N=100, Cap=100) ---
        {'n': (80, 120), 'cap': (90, 110), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'n': (80, 120), 'cap': (90, 110), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'n': (80, 120), 'cap': (90, 110), 'mode': 'heavy', 'train': 20, 'test': 10},
    ]

    generated_train_paths = []
    generated_test_paths = []
    global_seed_counter = 0

    print(f"Start generating {len(TASKS)} CVRP datasets using PyVRP...")
    print("=" * 60)

    for i, task in enumerate(TASKS):
        t_start = time.time()
        n_cfg = task['n']
        cap_cfg = task['cap']
        mode = task['mode']
        train_num = task['train']
        test_num = task['test']

        # --- 格式化文件名 ---
        # N 字符串
        n_str = str(n_cfg) if isinstance(n_cfg, int) else f"{n_cfg[0]}-{n_cfg[1]}"
        # Cap 字符串 (新增)
        cap_str = str(cap_cfg) if isinstance(cap_cfg, int) else f"{cap_cfg[0]}-{cap_cfg[1]}"

        dist_tag = mode

        print(f"\n[{i + 1}/{len(TASKS)}] Mode: {dist_tag.upper()} | N={n_str} | Cap={cap_str}")

        # --- Train ---
        train_seed = global_seed_counter
        fname_train = f'cvrp_{dist_tag}_cap{cap_str}_n{n_str}_num{train_num}_train.pkl'

        gen_train = CVRPGenerator(train_num, n_cfg, cap_cfg, mode=mode, seed_offset=train_seed)
        save_dataset(gen_train.generate_instances(), fname_train)

        generated_train_paths.append(f"./{fname_train}")
        global_seed_counter += 1000

        # --- Test ---
        test_seed = global_seed_counter + 500
        fname_test = f'cvrp_{dist_tag}_cap{cap_str}_n{n_str}_num{test_num}_test.pkl'

        gen_test = CVRPGenerator(test_num, n_cfg, cap_cfg, mode=mode, seed_offset=test_seed)
        save_dataset(gen_test.generate_instances(), fname_test)

        generated_test_paths.append(f"./{fname_test}")
        global_seed_counter += 1000

        print(f"   >>> Task finished in {time.time() - t_start:.2f}s")

    print("\n" + "=" * 60)
    print("task = CVRPSEvaluation(")
    print(f"    timeout_seconds=120,")
    print(f"    run_mode='run_mode',")
    print(f"    training_datasets={generated_train_paths},")
    print(f"    testing_datasets={generated_test_paths},")
    print(f"    whocall='dyca')")
    print("\n" + "=" * 60)