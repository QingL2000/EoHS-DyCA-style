import numpy as np
import pickle as pkl
import multiprocessing
import elkai
import matplotlib.pyplot as plt
import os
from typing import List, Tuple, Union


# ==========================================
# 1. 核心分布生成逻辑 (保持不变)
# ==========================================

def generate_uniform_coords(n_cities):
    return np.random.rand(n_cities, 2)


def generate_clustered_coords(n_cities, n_clusters=3, std=0.07):
    centers = np.random.rand(n_clusters, 2)
    coords = []
    points_per_cluster = n_cities // n_clusters
    for i in range(n_clusters):
        count = points_per_cluster if i < n_clusters - 1 else n_cities - (n_clusters - 1) * points_per_cluster
        cluster_coords = centers[i] + np.random.normal(0, std, (count, 2))
        coords.append(cluster_coords)
    coords = np.concatenate(coords, axis=0)
    return np.clip(coords, 0.0, 1.0)


def generate_explosion_coords(n_cities):
    n_dense = n_cities // 2
    n_sparse = n_cities - n_dense
    center_coords = 0.5 + np.random.normal(0, 0.05, (n_dense, 2))
    sparse_coords = np.random.rand(n_sparse, 2)
    coords = np.concatenate([center_coords, sparse_coords], axis=0)
    return np.clip(coords, 0.0, 1.0)


# ==========================================
# 2. GetData 类 (修改：支持指定分布模式)
# ==========================================

class GetData():
    def __init__(self, n_instance, n_cities_range, seed_offset=0, dist_mode='mixed'):
        """
        :param dist_mode: 'mixed', 'uniform', 'clustered', 'explosion'
        """
        self.n_instance = n_instance
        self.n_cities_range = n_cities_range
        self.seed_offset = seed_offset
        self.dist_mode = dist_mode.lower()  # 统一转小写
        self.instance_data = []

    def lkh(self, distance_matrix):
        result_matrix = (distance_matrix * 10000).astype(int).tolist()
        cities = elkai.DistanceMatrix(result_matrix)
        route = cities.solve_tsp(runs=1)
        route_length = 0
        for i in range(len(route) - 1):
            from_city = route[i]
            to_city = route[i + 1]
            route_length += distance_matrix[from_city][to_city]
        route_length += distance_matrix[route[-1]][route[0]]
        return route_length

    def _process_instance(self, args) -> dict:
        idx, n_c = args
        current_seed = 2025 + self.seed_offset + idx
        np.random.seed(current_seed)

        # === 修改核心：根据 dist_mode 决定分布类型 ===
        if self.dist_mode == 'mixed':
            dist_type_idx = idx % 3  # 0: Uniform, 1: Clustered, 2: Explosion
        elif self.dist_mode == 'uniform':
            dist_type_idx = 0
        elif self.dist_mode == 'clustered':
            dist_type_idx = 1
        elif self.dist_mode == 'explosion':
            dist_type_idx = 2
        else:
            raise ValueError(f"Unknown dist_mode: {self.dist_mode}")
        # ==========================================

        if dist_type_idx == 0:
            coords = generate_uniform_coords(n_c)
            d_type = 'Uniform'
        elif dist_type_idx == 1:
            n_clusters = np.random.randint(3, 6)
            coords = generate_clustered_coords(n_c, n_clusters=n_clusters)
            d_type = 'Clustered'
        else:
            coords = generate_explosion_coords(n_c)
            d_type = 'Explosion'

        distances = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis, :, :], axis=2)
        baseline_length = self.lkh(distances)

        return {
            'coords': coords,
            'distances': distances,
            'label': baseline_length,
            'type': d_type,
            'n_cities': n_c
        }

    def generate_instances(self, n_processes: int = None):
        np.random.seed(2025 + self.seed_offset)
        tasks = []
        for i in range(self.n_instance):
            # 处理固定尺寸或范围尺寸
            if isinstance(self.n_cities_range, int):
                n_c = self.n_cities_range
            else:
                n_c = np.random.randint(self.n_cities_range[0], self.n_cities_range[1] + 1)
            tasks.append((i, n_c))

        if n_processes is None:
            n_processes = multiprocessing.cpu_count()

        print(
            f"Generating {self.n_instance} instances | Mode: {self.dist_mode} | Size: {self.n_cities_range} | Seed: {self.seed_offset}")

        with multiprocessing.Pool(processes=n_processes) as pool:
            self.instance_data = pool.map(self._process_instance, tasks)
        return self.instance_data

    def plot_instances(self, n_plot=3, title_suffix=""):
        if not self.instance_data:
            return
        plt.figure(figsize=(12, 4))

        # 尝试选取不同类型的图来展示（如果是mixed的话）
        types_found = set()
        plot_indices = []
        for i, data in enumerate(self.instance_data):
            if data['type'] not in types_found:
                types_found.add(data['type'])
                plot_indices.append(i)
            if len(types_found) >= 3:
                break

        # 如果不够3个（比如纯uniform模式），就补齐
        current_idx = 0
        while len(plot_indices) < 3 and current_idx < len(self.instance_data):
            if current_idx not in plot_indices:
                plot_indices.append(current_idx)
            current_idx += 1

        for i, idx in enumerate(plot_indices[:3]):
            data = self.instance_data[idx]
            coords = data['coords']
            plt.subplot(1, 3, i + 1)
            plt.scatter(coords[:, 0], coords[:, 1], c='blue', alpha=0.6, s=15)
            plt.scatter(coords[0, 0], coords[0, 1], c='red', marker='*', s=100)
            plt.title(f'{data["type"]}\nN={data["n_cities"]}, Opt={data["label"]:.2f}')
            plt.xlim(0, 1);
            plt.ylim(0, 1);
            plt.gca().set_aspect('equal')

        plt.suptitle(f"TSP Samples {title_suffix}", fontsize=14)
        plt.tight_layout()
        plt.show()


# ==========================================
# 3. 改造后的主执行流程 (批量配置化)
# ==========================================

def save_dataset(data, filename):
    with open(filename, 'wb') as f:
        pkl.dump(data, f)
    print(f"Saved: {filename}")


if __name__ == '__main__':
    # ================= 批量生成配置区域 =================

    # 在这里定义你想生成的所有任务
    # 格式：{'size': 整数或元组, 'mode': 'mixed'/'uniform'/'clustered'/'explosion', 'train': 数量, 'test': 数量}

    TASKS = [
        # --- 场景1: 混合分布 (Mixed) ---
        # {'size': (20, 50), 'mode': 'mixed', 'train': 30, 'test': 10},

        # --- 场景2: 特定分布 (Specific) ---
        {'size': (10, 30), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'size': (10, 30), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'size': (10, 30), 'mode': 'explosion', 'train': 20, 'test': 10},

        {'size': (40, 60), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'size': (40, 60), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'size': (40, 60), 'mode': 'explosion', 'train': 20, 'test': 10},

        {'size': (120, 150), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'size': (120, 150), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'size': (120, 150), 'mode': 'explosion', 'train': 20, 'test': 10},

        {'size': (180, 200), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'size': (180, 200), 'mode': 'clustered', 'train': 20, 'test': 10},
        {'size': (180, 200), 'mode': 'explosion', 'train': 20, 'test': 10},

        # --- 场景3: 大规模范围 ---
        # {'size': (150, 200),'mode': 'mixed',      'train': 50, 'test': 10},
    ]

    SHOW_PLOTS = True  # 是否弹窗画图 (批量生成建议 False)

    # ===================================================

    generated_train_paths = []
    generated_test_paths = []

    # 用于确保不同批次任务的随机种子不重复
    global_seed_counter = 0

    print(f"Start processing {len(TASKS)} tasks...\n" + "=" * 60)

    for i, task in enumerate(TASKS):
        size_cfg = task['size']
        mode = task['mode']
        train_num = task['train']
        test_num = task['test']

        # 1. 解析尺寸名称用于文件名
        if isinstance(size_cfg, int):
            size_name = str(size_cfg)
            n_cities_range = (size_cfg, size_cfg)  # 统一转为元组处理
        else:
            size_name = f"{size_cfg[0]}-{size_cfg[1]}"
            n_cities_range = size_cfg

        # 2. 确定文件名标签 (mixed -> heterogeneous, others -> name)
        # 如果是 mixed，保持你原来的命名风格 'heterogeneous'
        # 如果是单一分布，文件名体现具体分布
        dist_tag = "heterogeneous" if mode == 'mixed' else mode

        print(f"\n[Task {i + 1}/{len(TASKS)}] Size: {size_name}, Mode: {mode}")

        # ----------------------------------------
        # 生成 Train Set
        # ----------------------------------------
        if train_num > 0:
            train_seed = global_seed_counter
            filename_train = f'tsp_{dist_tag}_size{size_name}_num{train_num}_train.pkl'

            gen_train = GetData(train_num, n_cities_range, seed_offset=train_seed, dist_mode=mode)
            train_data = gen_train.generate_instances()

            save_dataset(train_data, filename_train)
            generated_train_paths.append(f"./{filename_train}")

            if SHOW_PLOTS: gen_train.plot_instances(title_suffix=f"(Train {size_name} {mode})")

            global_seed_counter += 10000  # 推进种子计数器

        # ----------------------------------------
        # 生成 Test Set
        # ----------------------------------------
        if test_num > 0:
            test_seed = global_seed_counter + 5000  # 测试集种子偏移
            filename_test = f'tsp_{dist_tag}_size{size_name}_num{test_num}_test.pkl'

            gen_test = GetData(test_num, n_cities_range, seed_offset=test_seed, dist_mode=mode)
            test_data = gen_test.generate_instances()

            save_dataset(test_data, filename_test)
            generated_test_paths.append(f"./{filename_test}")

            global_seed_counter += 10000  # 推进种子计数器

    # ===========================================
    # 4. 自动输出 Copy-Paste 友好的代码
    # ===========================================

    print("\n" + "=" * 60)
    print("Done! Copy the code below to your evaluation script:")
    print("=" * 60 + "\n")

    # 默认选最后一个生成的测试集，如果没有则为 None
    default_test_path = generated_test_paths[-1] if generated_test_paths else "None"

    print("task = TSPSEvaluation(")
    print(f"    timeout_seconds=120,")
    print(f"    run_mode=run_mode,")
    print(f"    # Generated {len(generated_train_paths)} training datasets:")
    print(f"    training_dataset_path_list={generated_train_paths},")
    print(f"    testing_dataset='{default_test_path}',")
    print(f"    whocall='dyca')")
    print("\n" + "=" * 60)