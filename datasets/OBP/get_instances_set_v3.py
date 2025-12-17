import numpy as np
import pickle as pkl
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import List, Tuple, Union


# ==========================================
# 1. 核心分布生成逻辑 (保持不变)
# ==========================================

def generate_uniform_instance(n_items, capacity):
    # 生成均匀分布 [1, capacity]
    items = np.random.randint(1, capacity + 1, size=n_items)
    return items.tolist(), 'Uniform'


def generate_weibull_instance(n_items, capacity, shape=1.5, scale_ratio=0.25):
    # 生成 Weibull 长尾分布
    scale = capacity * scale_ratio
    samples = np.random.weibull(shape, n_items) * scale
    samples = np.clip(samples, 1, capacity)
    items = np.round(samples).astype(int)
    items = np.maximum(items, 1)  # 修正0值
    return items.tolist(), 'Weibull'


def generate_bimodal_instance(n_items, capacity):
    # 生成双峰分布 (小物品 + 大物品)
    small_low = int(capacity * 0.1)
    small_high = int(capacity * 0.2)
    large_low = int(capacity * 0.8)
    large_high = int(capacity * 0.9)

    # 边界保护
    small_low = max(1, small_low)
    small_high = max(small_low + 1, small_high)
    large_low = max(small_high + 1, large_low)
    large_high = max(large_low + 1, capacity)

    items = []
    for _ in range(n_items):
        if np.random.random() < 0.5:
            val = np.random.randint(small_low, small_high)
        else:
            val = np.random.randint(large_low, large_high)
        items.append(val)
    return items, 'Bi-modal'


# ==========================================
# 2. 数据集生成器 (修改：支持指定分布模式)
# ==========================================

def generate_dataset(
        num_instances,
        num_items_range,
        capacity=100,
        dist_mode='mixed',  # 新增：指定分布模式
        seed_offset=0
):
    dataset = {}

    # 统一将模式转为标准 key
    mode_map = {
        'mixed': 'mixed',
        'uniform': 'Uniform',
        'weibull': 'Weibull',
        'bimodal': 'Bi-modal',
        'bi-modal': 'Bi-modal'
    }
    target_mode = mode_map.get(dist_mode.lower(), 'mixed')

    # === 决定每个实例的类型 ===
    np.random.seed(2025 + seed_offset)  # 全局随机控制类型分布

    if target_mode == 'mixed':
        # 1:1:1 混合
        n_uniform = int(num_instances * (1 / 3))
        n_weibull = int(num_instances * (1 / 3))
        n_bimodal = num_instances - n_uniform - n_weibull
        types = ['Uniform'] * n_uniform + ['Weibull'] * n_weibull + ['Bi-modal'] * n_bimodal
        np.random.shuffle(types)
    else:
        # 单一分布
        types = [target_mode] * num_instances

    # === 生成实例 ===
    for i, dist_type in enumerate(types):
        current_seed = seed_offset + i
        np.random.seed(current_seed)  # 局部随机控制物品生成

        # 处理长度范围
        if isinstance(num_items_range, int):
            n_items = num_items_range
        else:
            n_items = np.random.randint(num_items_range[0], num_items_range[1] + 1)

        if dist_type == 'Uniform':
            items, desc = generate_uniform_instance(n_items, capacity)
        elif dist_type == 'Weibull':
            items, desc = generate_weibull_instance(n_items, capacity)
        elif dist_type == 'Bi-modal':
            items, desc = generate_bimodal_instance(n_items, capacity)

        dataset[f'instance_{i}'] = {
            'capacity': capacity,
            'num_items': n_items,
            'distribution_type': dist_type,
            'items': items,
            'desc': desc
        }

    return dataset


# ==========================================
# 3. 显式绘图模块
# ==========================================

def plot_dataset_distributions(dataset, capacity, title_suffix=""):
    """
    可视化数据集中的分布形态 (兼容单一分布和混合分布)
    """
    data_map = {'Uniform': [], 'Weibull': [], 'Bi-modal': []}

    # 收集数据
    for instance in dataset.values():
        d_type = instance['distribution_type']
        if d_type in data_map:
            data_map[d_type].extend(instance['items'])

    # 过滤掉没有数据的类型
    active_types = [k for k, v in data_map.items() if len(v) > 0]
    if not active_types: return

    sns.set_theme(style="whitegrid")
    # 动态调整图的数量
    fig, axes = plt.subplots(1, len(active_types), figsize=(5 * len(active_types), 4), sharey=False)
    if len(active_types) == 1: axes = [axes]  # 确保是列表方便遍历

    colors = {'Uniform': '#3498db', 'Weibull': '#e67e22', 'Bi-modal': '#2ecc71'}

    for ax, key in zip(axes, active_types):
        items = data_map[key]
        plot_data = np.random.choice(items, 5000, replace=False) if len(items) > 5000 else items

        sns.histplot(plot_data, bins=30, kde=True, ax=ax, color=colors[key], stat="density", edgecolor=None)
        ax.set_title(key, fontsize=12, fontweight='bold')
        ax.set_xlabel('Item Size')
        ax.set_xlim(0, capacity)
        ax.set_ylabel('Density')

    plt.suptitle(f'OBP Item Size Distribution (Cap={capacity}) {title_suffix}', fontsize=14, y=1.05)
    plt.tight_layout()
    plt.show()


def save_dataset(data, filename):
    with open(filename, 'wb') as f:
        pkl.dump(data, f)
    print(f"Saved: {filename}")


# ==========================================
# 4. 主程序 (批量任务配置)
# ==========================================

if __name__ == '__main__':

    # ================= 批量生成配置区域 =================
    # cap: 容量
    # size: 序列长度 (整数或元组)
    # mode: 'mixed', 'uniform', 'weibull', 'bimodal'

    TASKS = [
        # --- 组1: 标准长度 (100 Items), 混合分布 vs 单一分布 ---
        # {'cap': 100, 'size': 100, 'mode': 'mixed', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (200, 500), 'mode': 'uniform',  'train': 20, 'test': 10},
        {'cap': 100, 'size': (200, 500), 'mode': 'weibull', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (200, 500), 'mode': 'bimodal', 'train': 20, 'test': 10},

        {'cap': 100, 'size': (800, 1000), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (800, 1000), 'mode': 'weibull', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (800, 1000), 'mode': 'bimodal', 'train': 20, 'test': 10},

        {'cap': 100, 'size': (1200, 1500), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (1200, 1500), 'mode': 'weibull', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (1200, 1500), 'mode': 'bimodal', 'train': 20, 'test': 10},

        {'cap': 100, 'size': (1700, 2000), 'mode': 'uniform', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (1700, 2000), 'mode': 'weibull', 'train': 20, 'test': 10},
        {'cap': 100, 'size': (1700, 2000), 'mode': 'bimodal', 'train': 20, 'test': 10},

        # --- 组2: 长序列 (200-500 Items), 大容量 ---
        {'cap': 200, 'size': (200, 2000), 'mode': 'uniform', 'train': 0, 'test': 10},
        {'cap': 500, 'size': (200, 2000), 'mode': 'uniform', 'train': 0, 'test': 10},
        # {'cap': 500, 'size': (50, 100), 'mode': 'weibull', 'train': 0, 'test': 10},
        # {'cap': 500, 'size': (50, 100), 'mode': 'bimodal', 'train': 0, 'test': 10},

    ]

    SHOW_PLOTS = True  # 批量生成建议设为 False
    # ===================================================

    generated_train_paths = []
    generated_test_paths = []
    global_seed_counter = 0  # 保证任务间的种子不重复

    print(f"Start processing {len(TASKS)} tasks...\n" + "=" * 60)

    for i, task in enumerate(TASKS):
        cap = task['cap']
        size_cfg = task['size']
        mode = task['mode']
        train_num = task['train']
        test_num = task['test']

        # 1. 解析 Size 字符串
        if isinstance(size_cfg, int):
            size_name = str(size_cfg)
            size_range = size_cfg  # 传递给函数
        else:
            size_name = f"{size_cfg[0]}-{size_cfg[1]}"
            size_range = size_cfg

        # 2. 解析文件名标签
        dist_tag = "heterogeneous" if mode == 'mixed' else mode.lower()

        print(f"\n[Task {i + 1}/{len(TASKS)}] Cap: {cap}, Size: {size_name}, Mode: {mode}")

        # ----------------------------------------
        # 生成 Train Set
        # ----------------------------------------
        if train_num > 0:
            train_seed = global_seed_counter
            filename_train = f'obp_{dist_tag}_cap{cap}_len{size_name}_num{train_num}_train.pkl'

            train_data = generate_dataset(
                num_instances=train_num,
                num_items_range=size_range,
                capacity=cap,
                dist_mode=mode,
                seed_offset=train_seed
            )

            save_dataset(train_data, filename_train)
            generated_train_paths.append(f"./{filename_train}")

            if SHOW_PLOTS:
                plot_dataset_distributions(train_data, cap, title_suffix=f"(Train {mode})")

            global_seed_counter += 10000

        # ----------------------------------------
        # 生成 Test Set
        # ----------------------------------------
        if test_num > 0:
            test_seed = global_seed_counter + 5000
            filename_test = f'obp_{dist_tag}_cap{cap}_len{size_name}_num{test_num}_test.pkl'

            test_data = generate_dataset(
                num_instances=test_num,
                num_items_range=size_range,
                capacity=cap,
                dist_mode=mode,
                seed_offset=test_seed
            )

            save_dataset(test_data, filename_test)
            generated_test_paths.append(f"./{filename_test}")

            if SHOW_PLOTS:
                # 只画第一个任务或者特定任务的图，避免弹窗太多
                pass

            global_seed_counter += 10000

    # ===========================================
    # 5. 输出 Evaluation 代码 (修正后的格式)
    # ===========================================

    print("\n" + "=" * 60)
    print("Done! Copy the code below to your evaluation script:")
    print("=" * 60 + "\n")

    print("task = OBPSEvaluation(")
    print(f"    timeout_seconds=120,")
    print(f"    run_mode=run_mode,")
    print(f"    training_datasets={generated_train_paths},")
    print(f"    testing_datasets={generated_test_paths},")
    print(f"    whocall='dyca')")
    print("\n" + "=" * 60)
