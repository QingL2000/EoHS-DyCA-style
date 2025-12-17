import pickle
import numpy as np
import time
from tqdm import tqdm
from pyvrp import Model
from pyvrp.stop import MaxRuntime


def load_data(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def solve_instance_pyvrp(instance, time_limit=2.0, seed=42):
    coordinates, _, demands, capacity = instance

    # 1. 坐标缩放 (Float -> Int)
    # PyVRP 使用整数坐标计算精度最高
    SCALING_FACTOR = 10000
    coords_scaled = (coordinates * SCALING_FACTOR).astype(int)

    m = Model()

    # 2. 添加 Depot (索引0)
    # 必须确保 Depot 没有任何需求
    m.add_depot(x=coords_scaled[0][0], y=coords_scaled[0][1])

    # 3. 添加 Clients (索引1~N)
    for i in range(1, len(coords_scaled)):
        m.add_client(
            x=coords_scaled[i][0],
            y=coords_scaled[i][1],
            delivery=int(demands[i])
        )

    # 4. 添加车辆
    # 关键修改：提供更多的车辆，防止因车辆数不足导致无解
    # 虽然理论上 N 辆够了，但在极难的装箱约束下，求解器可能需要更多余地
    m.add_vehicle_type(capacity=int(capacity), num_available=len(coords_scaled) * 2)

    # 5. 求解
    # 增加 display=False 防止刷屏
    res = m.solve(stop=MaxRuntime(time_limit), seed=seed, display=False)

    # 6. 关键检查：是否可行
    if res.best.is_feasible():
        # 使用 res.best.distance() 获取纯路程距离，不含任何惩罚
        # 然后除以缩放因子还原
        real_distance = res.best.distance() / SCALING_FACTOR

        routes = []
        for route in res.best.routes():
            routes.append(route.visits())  # 获取访问序列

        return real_distance, routes, True
    else:
        # 依然无解，返回 None
        return None, None, False


if __name__ == '__main__':
    input_path = './data_cvrp_10_150_256.pkl'
    output_path = './baseline_results_pyvrp_2.pkl'

    # 如果数据太难，适当增加时间
    TIME_LIMIT_PER_INSTANCE = 2.0

    print(f"Loading data from {input_path}...")
    data = load_data(input_path)

    results = []
    infeasible_count = 0

    print("Starting solver...")
    start_time = time.time()

    # 使用 tqdm 显示进度
    for i, instance in tqdm(enumerate(data), total=len(data)):
        cost, routes, is_feasible = solve_instance_pyvrp(instance, time_limit=TIME_LIMIT_PER_INSTANCE)

        if is_feasible:
            results.append({
                "id": i,
                "cost": cost,
                "routes": routes
            })
        else:
            infeasible_count += 1
            # 打印一下哪个例子出问题了，方便debug
            capacity = instance[3]
            n_cities = len(instance[0])
            print(f"\n[Warning] Instance {i} is Infeasible! (N={n_cities}, Cap={capacity})")

    total_time = time.time() - start_time

    valid_count = len(results)
    if valid_count > 0:
        avg_cost = np.mean([r['cost'] for r in results])
        print(f"\nCompleted in {total_time:.2f}s.")
        print(f"Solved: {valid_count}/{len(data)}")
        print(f"Infeasible: {infeasible_count}")
        print(f"Average Cost (Valid Only): {avg_cost:.4f}")

        with open(output_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Results saved to {output_path}")
    else:
        print("\nAll instances failed to solve. Check data constraints.")