
from __future__ import annotations

from typing import Optional, Tuple, List, Any, Set
import gymnasium as gym
import numpy as np

import concurrent.futures
import threading # <--- 【修正】导入线程库
import math

from llm4ad.base import Evaluation
from llm4ad.task.machine_learning.moon_lander.template import template_program, task_description, \
    non_image_representation_explanation

import traceback
import matplotlib
import warnings

matplotlib.use('Agg')  # 选择不显示的后端
import matplotlib.pyplot as plt
import io
from io import BytesIO
import base64
import copy
import time

__all__ = ['MoonLanderEvaluation']


# def evaluate(env: gym.Env, action_select: callable) -> float | None:


class MoonLanderEvaluation(Evaluation):
    """Evaluator for moon lander problem."""

    def __init__(self, whocall='Eoh', max_steps=200,
                 timeout_seconds=300,
                 avg_time_per_instance_sec: float = 5.0,  # 【新】估算单个实例的运行时间
                 max_parallel_instances: int = 4,
                 **kwargs):
        """
            Args:
                - 'max_steps' (int): Maximum number of steps allowed per episode in the MountainCar-v0 environment (default is 500).
                - '**kwargs' (dict): Additional keyword arguments passed to the parent class initializer.
                - ‘instance_set’： {ID: configuration}的dict来作为instance_set，其中ID是int编号，configuration是用于建立单个实例测评环境的配置。
            Attributes:
                - 'env' (gym.Env): The MountainCar-v0 environment with a modified maximum episode length.
        """
        # TODO 外面传进来的特征处理器还没用
        super().__init__(
            template_program=template_program,
            task_description=task_description,
            use_numba_accelerate=False,
            timeout_seconds=timeout_seconds
        )

        self.env_name = 'LunarLander-v3'
        self.env_max_episode_steps = max_steps
        self.whocall = whocall
        self.non_image_representation_explanation = non_image_representation_explanation
        self.max_parallel_instances = max(1, max_parallel_instances)

        # --- 实例集处理 ---
        self._mode = kwargs.get('run_mode', 'Training')
        self.instance_set = kwargs.get('instance_set')
        self.instance_id_set = tuple(self.instance_set.keys()) # 训练阶段才会用到
        if self._mode == 'Training' and not self.instance_set:
            # 使用更标准的 Python 异常处理
            raise ValueError("没有提供Training实例集 (instance_set)，无法进行评估。")

        self.ins_to_be_solve_set = kwargs.get('ins_to_be_solve_set')
        if self._mode == 'Using' and not self.ins_to_be_solve_set:
            # 使用更标准的 Python 异常处理
            raise ValueError("没有提供Testing实例集 (ins_to_be_solve_set)，无法进行评估。")

        if self._mode == 'Combined' and (not self.instance_set or not self.ins_to_be_solve_set):
            # 使用更标准的 Python 异常处理
            raise ValueError("缺少Training或Testing实例集 ，无法进行评估。")

        # 如果想增加难度，以下配置其实也可以写入configuration
        self.gravity = kwargs.get('gravity', -10.0)
        self.enable_wind = kwargs.get('enable_wind', False)
        self.wind_power = kwargs.get('wind_power', 15.0)
        self.turbulence_power = kwargs.get('turbulence_power', 1.5)

        # --- 4. 【修改】计算健壮的 L1 超时 ---
        try:
            # 找到训练或测试中最大的实例集数量
            num_training_instances = len(self.instance_set) if self.instance_set else 0
            num_testing_instances = len(self.ins_to_be_solve_set) if self.ins_to_be_solve_set else 0

            # 我们关心的是 L2 评估中 *可能* 运行的最长任务
            max_instances_to_run = max(num_training_instances, num_testing_instances)

            if max_instances_to_run == 0:
                # 至少给一个实例的时间
                max_instances_to_run = 1

                # 由于所有实例时间大致相等
            # 增加 2 秒缓冲，作为最坏情况的“最长实例”
            max_instance_time = avg_time_per_instance_sec + 5.0
            total_serial_time = max_instances_to_run * avg_time_per_instance_sec

            # 使用与 Java 版相同的健壮估算公式
            estimated_robust_time = (total_serial_time / self.max_parallel_instances) + max_instance_time

            # 增加 10 秒Python开销缓冲 和 10% 的方差缓冲
            variance_buffer = 0.10
            overhead_buffer = 10.0

            final_framework_timeout = (estimated_robust_time * (1 + variance_buffer)) + overhead_buffer

            # 【关键】覆盖父类的 timeout_seconds 属性
            self.timeout_seconds = final_framework_timeout

            print(f"MoonLanderEvaluation Initialized (Robust Timeout):")
            print(f"  - Max instances (train/test): {max_instances_to_run}")
            print(f"  - L3 Parallelism: {self.max_parallel_instances} workers")
            print(f"  - Assumed avg time/instance: {avg_time_per_instance_sec:.2f} s")
            print(f"  - Estimated robust parallel time: {estimated_robust_time:.2f} s")
            print(f"  - ==> Setting SecureEvaluator framework timeout to: {self.timeout_seconds:.2f} s")

        except Exception as e:
            print(f"Warning: Failed to calculate robust timeout ({e}). Using provided default {timeout_seconds}s.")
            # 如果计算失败，回退到用户提供（或默认）的超时
            self.timeout_seconds = timeout_seconds

        # --- 特征处理 ---

        self.instance_feature = {}
        self.to_be_solve_ins_feature = {}
        self._generate_instance_features()      # If you have

    def feature_pipeline(self, seed, env_max_episode_steps=100):
        """No action → feature."""
        env = gym.make('LunarLander-v3', render_mode='rgb_array',
                       gravity=-10,
                       enable_wind=False,
                       wind_power=15,
                       turbulence_power=1.5)
        observation, _ = env.reset(seed=seed)  # initialization
        action = 0
        observations = []
        flash_calculator = 0
        for i in range(env_max_episode_steps + 1):  # protect upper limits
            observation, reward, done, truncated, info = env.step(action)
            if flash_calculator >= 5:
                observations.append(observation)
                flash_calculator = 0
            flash_calculator += 1
        observations = np.array(observations)
        env.close()
        feature_x = observations[:, 0]
        feature_y = observations[:, 1]
        feature = np.concatenate((feature_x, feature_y)) * 10
        return feature.tolist()

    def _generate_instance_features(self):
        """为所有实例生成特征，并存储在 instance_feature 属性中。"""
        if self.instance_feature:
            warnings.warn("训练实例特征已存在，将重新生成。")
        if self.to_be_solve_ins_feature:
            warnings.warn("待求解实例特征已存在，将重新生成。")

        self.instance_feature.clear()
        self.to_be_solve_ins_feature.clear()
        for instance_id, config in self.instance_set.items():
            feature = self.feature_pipeline(config)
            self.instance_feature[instance_id] = feature
        for instance_id, config in self.ins_to_be_solve_set.items():
            feature = self.feature_pipeline(config)
            self.to_be_solve_ins_feature[instance_id] = feature

    def evaluate(self, action_select: callable, ins_to_be_evaluated_id: Set | List | None=None, training_mode=True) -> Optional[dict, list]:
        ins_to_be_evaluated_set = self.instance_set
        if not training_mode:
            ins_to_be_evaluated_set = self.ins_to_be_solve_set

        if not ins_to_be_evaluated_id:
            ins_to_be_evaluated_id = set(self.instance_set.keys())
            if not training_mode:
                ins_to_be_evaluated_id = set(self.ins_to_be_solve_set.keys())

        instance_performance = {}
        total_rewards = {}
        image64s = {}
        observations = {}
        num_episodes = len(ins_to_be_evaluated_id)
        episodes_recorder = {}

        total_fuel = 0
        success_count = 0

        # --- L3 并行评估 ---
        results_lock = threading.Lock()
        futures_to_ins_id = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel_instances) as executor:
            # print(
            #     f"MoonLander: Starting PARALLEL evaluation of {num_episodes} instances (max_workers={self.max_parallel_instances})...")

            # 提交所有任务
            for ins_id in ins_to_be_evaluated_id:
                env_seed = ins_to_be_evaluated_set[ins_id]
                # 'action_select' 是从L2进程的上下文中传递的，对所有L3线程可见
                future = executor.submit(self.evaluate_single, action_select, env_seed)
                futures_to_ins_id[future] = ins_id

            # 异步收集结果
            for future in concurrent.futures.as_completed(futures_to_ins_id):
                ins_id = futures_to_ins_id[future]
                # each_evaluate_result = (infos, canvas)
                each_evaluate_result = future.result()

                if each_evaluate_result is not None:
                    infos = each_evaluate_result[0]
                    # --- 【修正】在锁的保护下写入所有共享数据 ---
                    with results_lock:
                        total_rewards[ins_id] = infos['episode_reward']
                        total_fuel += infos['episode_fuel']  # <--- 现在是安全的
                        image64s[ins_id] = each_evaluate_result[1]
                        observations[ins_id] = infos['observations']
                        if infos['episode_reward'] >= 200:
                            success_count += 1  # <--- 现在是安全的
                        episodes_recorder[ins_id] = infos

                        instance_performance[ins_id] = {
                            'score': infos['episode_reward'],
                            'evaluate_time': infos['evaluate_time']
                        }
                else:
                    with results_lock:
                        print(f"Warning: Instance {ins_id} returned None.")
                        instance_performance[ins_id] = {'score': -float('inf'), 'evaluate_time': 0}

        # --- 聚合 (保持不变) ---
        # 检查是否有任何有效结果
        if not total_rewards:
            print("Evaluation failed: No valid rewards were collected.")
            return None

        mean_reward = np.mean(list(total_rewards.values()))
        mean_fuel = total_fuel / num_episodes
        success_rate = success_count / num_episodes

        min_reward_id = min(total_rewards, key=total_rewards.get)
        chosen_image = image64s[min_reward_id]
        observation_chosen = observations[min_reward_id]

        # 标准化加权得分（权重α=0.6, β=0.2, γ=0.2）
        nws = (mean_reward / 200) * 0.6 + (1 - min(mean_fuel / 100, 1)) * 0.2 + success_rate * 0.2
        if self.whocall == 'mmeoh':
            encoded_base64 = self.create_base64(chosen_image, nws, episodes_recorder, min_reward_id)
            observation_chosen_str = str(observation_chosen)

            test_result = {
                'Mean Reward': mean_reward,
                'Mean Fuel': mean_fuel,
                'Success Rate': success_rate,
                'NWS': nws
            }
            return {'score': nws, 'image': encoded_base64, 'observation': observation_chosen_str,
                    'Test result': test_result}
        elif self.whocall == 'dyca':
            return {'all_ins_performance': instance_performance}    # {int ID:{'score': 0.1, 'evaluation_time':2}, ...}
        elif self.whocall == 'eohs':
            sorted_keys = sorted(instance_performance.keys())
            # 返回按 key 排序的 score 列表
            return ([instance_performance[k]['score'] for k in sorted_keys], instance_performance)
        else:
            return nws

    # def evaluate(self, action_select: callable, ins_to_be_evaluated_id: Set | List | None=None, training_mode=True) -> Optional[dict]:
    #     ins_to_be_evaluated_set = self.instance_set
    #     if not training_mode:
    #         ins_to_be_evaluated_set = self.ins_to_be_solve_set
    #     if not ins_to_be_evaluated_id:
    #         ins_to_be_evaluated_id = set(self.instance_set.keys())
    #         if not training_mode:
    #             ins_to_be_evaluated_id = set(self.ins_to_be_solve_set.keys())
    #
    #     try:
    #         instance_performance = {}
    #         total_rewards = {}
    #         image64s = {}
    #         observations = {}
    #         num_episodes = len(ins_to_be_evaluated_id)
    #         episodes_recorder = {}
    #
    #         total_fuel = 0
    #         success_count = 0
    #
    #         # --- L3 并行评估 ---
    #         results_lock = threading.Lock()
    #         futures_to_ins_id = {}
    #
    #         with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel_instances) as executor:
    #             # print(
    #             #     f"MoonLander: Starting PARALLEL evaluation of {num_episodes} instances (max_workers={self.max_parallel_instances})...")
    #
    #             # 提交所有任务
    #             for ins_id in ins_to_be_evaluated_id:
    #                 env_seed = ins_to_be_evaluated_set[ins_id]
    #                 # 'action_select' 是从L2进程的上下文中传递的，对所有L3线程可见
    #                 future = executor.submit(self.evaluate_single, action_select, env_seed)
    #                 futures_to_ins_id[future] = ins_id
    #
    #             # 异步收集结果
    #             for future in concurrent.futures.as_completed(futures_to_ins_id):
    #                 ins_id = futures_to_ins_id[future]
    #                 try:
    #                     # each_evaluate_result = (infos, canvas)
    #                     each_evaluate_result = future.result()
    #
    #                     if each_evaluate_result is not None:
    #                         infos = each_evaluate_result[0]
    #                         # --- 【修正】在锁的保护下写入所有共享数据 ---
    #                         with results_lock:
    #                             total_rewards[ins_id] = infos['episode_reward']
    #                             total_fuel += infos['episode_fuel']  # <--- 现在是安全的
    #                             image64s[ins_id] = each_evaluate_result[1]
    #                             observations[ins_id] = infos['observations']
    #                             if infos['episode_reward'] >= 200:
    #                                 success_count += 1  # <--- 现在是安全的
    #                             episodes_recorder[ins_id] = infos
    #
    #                             instance_performance[ins_id] = {
    #                                 'score': infos['episode_reward'],
    #                                 'evaluate_time': infos['evaluate_time']
    #                             }
    #                     else:
    #                         with results_lock:
    #                             print(f"Warning: Instance {ins_id} returned None.")
    #                             instance_performance[ins_id] = {'score': -float('inf'), 'evaluate_time': 0}
    #
    #                 except Exception as e:
    #                     # 处理在L3线程中发生的异常
    #                     with results_lock:
    #                         print(f"Error evaluating instance {ins_id}: {e}")
    #                         traceback.print_exc()
    #                         instance_performance[ins_id] = {'score': -float('inf'), 'evaluate_time': 0}
    #
    #         # --- 聚合 (保持不变) ---
    #         # 检查是否有任何有效结果
    #         if not total_rewards:
    #             print("Evaluation failed: No valid rewards were collected.")
    #             return None
    #
    #         mean_reward = np.mean(list(total_rewards.values()))
    #         mean_fuel = total_fuel / num_episodes
    #         success_rate = success_count / num_episodes
    #
    #         min_reward_id = min(total_rewards, key=total_rewards.get)
    #         chosen_image = image64s[min_reward_id]
    #         observation_chosen = observations[min_reward_id]
    #
    #         # 标准化加权得分（权重α=0.6, β=0.2, γ=0.2）
    #         nws = (mean_reward / 200) * 0.6 + (1 - min(mean_fuel / 100, 1)) * 0.2 + success_rate * 0.2
    #         if self.whocall == 'mmeoh':
    #             encoded_base64 = self.create_base64(chosen_image, nws, episodes_recorder, min_reward_id)
    #             observation_chosen_str = str(observation_chosen)
    #
    #             test_result = {
    #                 'Mean Reward': mean_reward,
    #                 'Mean Fuel': mean_fuel,
    #                 'Success Rate': success_rate,
    #                 'NWS': nws
    #             }
    #             return {'score': nws, 'image': encoded_base64, 'observation': observation_chosen_str,
    #                     'Test result': test_result}
    #         elif self.whocall == 'dyevo':
    #             return {'all_ins_performance': instance_performance}    # {int ID:{'score': 0.1, 'evaluation_time':2}, ...}
    #         else:
    #             return nws
    #     except Exception as e:
    #         print(f"Error during evaluation at evaluation.py Error Code 1: {e}")
    #         traceback.print_exc()  # 打印完整的异常堆栈信息
    #         return None

    def create_base64(self, original_input, fitness, recoder, which_image):
        """
        这个函数将图片变成base64的形式，最终输出base64
        """
        img_bytes = io.BytesIO()
        plt.imshow(original_input.astype(np.uint8))
        image_recode = recoder[which_image]

        if image_recode['done']:
            final_state = "Landed safely"
        elif image_recode['truncated']:
            final_state = "Crashed"
        else:
            final_state = "Landing failed"

        plt.title(f'Lander Trajectory over 200 steps\n Score: {fitness:.3f} | Final State: {final_state}')
        plt.axis('off')

        plt.savefig(img_bytes, format='png')
        img_bytes.seek(0)
        # 对图像进行base64编码
        img_base64 = base64.b64encode(img_bytes.read()).decode('utf-8')
        return img_base64

    def merge_evaluate(self, action_selects: List[callable], env_seeds=[42, 520, 1231, 114, 886]) -> Optional[dict]:
        try:
            total_rewards = []
            total_fuel = 0
            image64s = []
            observations = []
            success_count = 0
            num_episodes = len(env_seeds)
            episodes_recorder = {}
            for i in range(num_episodes):
                each_evaluate_result = self.evaluate_single_merge(action_selects, env_seed=env_seeds[i])
                if each_evaluate_result is not None:
                    infos = each_evaluate_result[0]
                    total_rewards.append(infos['episode_reward'])
                    total_fuel += infos['episode_fuel']
                    image64s.append(each_evaluate_result[1])
                    observations.append(infos['observations'])
                    if infos['episode_reward'] >= 200:
                        success_count += 1
                    episodes_recorder[f'{i}'] = infos

            mean_reward = np.mean(total_rewards)
            mean_fuel = total_fuel / num_episodes
            success_rate = success_count / num_episodes

            which_image = total_rewards.index(min(total_rewards))
            chosen_image = image64s[which_image]  # 默认选得分最低的一张
            observation_chosen = observations[which_image]

            # 标准化加权得分（权重α=0.6, β=0.2, γ=0.2）
            nws = (mean_reward / 200) * 0.6 + (1 - min(mean_fuel / 100, 1)) * 0.2 + success_rate * 0.2
            encoded_base64 = self.create_base64(chosen_image, nws, episodes_recorder, which_image)
            observation_chosen_str = str(observation_chosen)

            test_result = {
                'Mean Reward': mean_reward,
                'Mean Fuel': mean_fuel,
                'Success Rate': success_rate,
                'NWS': nws
            }
            if self.whocall == 'mmeoh':
                return {'score': nws, 'image': encoded_base64, 'observation': observation_chosen_str,
                        'Test result': test_result}
            else:
                return nws
        except Exception as e:
            print(e)
            traceback.print_exc()  # 打印完整的异常堆栈信息
            return None

    def evaluate_single_merge(self, action_selects: List[callable], env_seed=42):
        """Evaluate heuristic function on moon lander problem."""
        env = gym.make(self.env_name, render_mode='rgb_array',
                       gravity=self.gravity,
                       enable_wind=self.enable_wind,
                       wind_power=self.wind_power,
                       turbulence_power=self.turbulence_power)
        observation, _ = env.reset(seed=env_seed)  # initialization
        action = 0  # initial action
        episode_reward = 0
        episode_fuel = 0

        canvas = np.zeros((400, 600, 3), dtype=np.float32)
        observations = []

        pre_observation = copy.deepcopy(observation)
        observation, reward, done, truncated, info = env.step(action)

        flash_calculator = 0
        for i in range(self.env_max_episode_steps + 1):  # protect upper limits
            # Collect votes from all policies
            votes = []
            for policy in action_selects:
                voted_action = policy(observation, action, pre_observation)
                votes.append(voted_action)

            # Implement voting mechanism (majority vote)
            action_counts = {}
            for vote in votes:
                action_counts[vote] = action_counts.get(vote, 0) + 1

            # Select action with most votes
            action = max(action_counts.items(), key=lambda x: x[1])[0]

            pre_observation = copy.deepcopy(observation)
            observation, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            if action in [1, 2, 3]:
                episode_fuel += 1

            if flash_calculator >= 10:
                img = env.render()
                # 提取非黑色部分
                mask = np.any(img != [0, 0, 0], axis=-1)
                # 计算动态透明度

                alpha = i / self.env_max_episode_steps  # 假设最大步数为200，可以根据实际情况调整
                alpha = min(alpha, 1.0)  # 确保透明度不超过1
                # 将当前帧的非黑色部分叠加到画布上
                canvas[mask] = canvas[mask] * (1 - alpha) + img[mask] * alpha
                observation_str = ', '.join([f"{x:.3f}" for x in observation])
                observations.append(f"[{observation_str}]")
                flash_calculator = 0
            flash_calculator += 1

            if done or truncated or i == self.env_max_episode_steps:
                img = env.render()
                mask = np.any(img != [0, 0, 0], axis=-1)
                alpha = i / self.env_max_episode_steps  # 假设最大步数为200，可以根据实际情况调整
                alpha = min(alpha, 1.0)  # 确保透明度不超过1
                canvas[mask] = canvas[mask] * (1 - alpha) + img[mask] * alpha
                observation_str = ', '.join([f"{x:.3f}" for x in observation])
                observations.append(f"[{observation_str}]")
                # fitness = abs(observation[0]) + abs(yv[-2]) - (observation[6] + observation[7])
                env.close()
                infos = {'done': done,
                         'truncated': truncated,
                         'episode_fuel': episode_fuel,
                         'episode_reward': episode_reward,
                         'observations': observations}
                return infos, canvas

    def evaluate_single(self, action_select: callable, env_seed=42):
        """Evaluate heuristic function on moon lander problem."""
        start_time = time.time()
        env = gym.make(self.env_name, render_mode='rgb_array',
                       gravity=self.gravity,
                       enable_wind=self.enable_wind,
                       wind_power=self.wind_power,
                       turbulence_power=self.turbulence_power)
        observation, _ = env.reset(seed=env_seed)  # initialization
        action = 0  # initial action
        episode_reward = 0
        episode_fuel = 0

        canvas = np.zeros((400, 600, 3), dtype=np.float32)
        observations = []

        pre_observation = copy.deepcopy(observation)
        observation, reward, done, truncated, info = env.step(action)

        flash_calculator = 0
        for i in range(self.env_max_episode_steps + 1):  # protect upper limits
            action = action_select(observation,
                                   action,
                                   pre_observation)
            pre_observation = copy.deepcopy(observation)
            observation, reward, done, truncated, info = env.step(action)
            episode_reward += reward
            if action in [1, 2, 3]:
                episode_fuel += 1

            if flash_calculator >= 10:
                img = env.render()
                # 提取非黑色部分
                mask = np.any(img != [0, 0, 0], axis=-1)
                # 计算动态透明度

                alpha = i / self.env_max_episode_steps  # 假设最大步数为200，可以根据实际情况调整
                alpha = min(alpha, 1.0)  # 确保透明度不超过1
                # 将当前帧的非黑色部分叠加到画布上
                canvas[mask] = canvas[mask] * (1 - alpha) + img[mask] * alpha
                observation_str = ', '.join([f"{x:.3f}" for x in observation])
                observations.append(f"[{observation_str}]")
                flash_calculator = 0
            flash_calculator += 1

            if done or truncated or i == self.env_max_episode_steps:
                img = env.render()
                mask = np.any(img != [0, 0, 0], axis=-1)
                alpha = i / self.env_max_episode_steps  # 假设最大步数为200，可以根据实际情况调整
                alpha = min(alpha, 1.0)  # 确保透明度不超过1
                canvas[mask] = canvas[mask] * (1 - alpha) + img[mask] * alpha
                observation_str = ', '.join([f"{x:.3f}" for x in observation])
                observations.append(f"[{observation_str}]")
                # fitness = abs(observation[0]) + abs(yv[-2]) - (observation[6] + observation[7])
                env.close()
                end_time = time.time()
                infos = {'done': done,
                         'truncated': truncated,
                         'episode_fuel': episode_fuel,
                         'episode_reward': episode_reward,
                         'observations': observations,
                         'evaluate_time': end_time - start_time}
                return infos, canvas

    def evaluate_program(self, program_str: str, callable_func: callable, **kwargs) -> Any | None:
        ins_to_be_evaluated_id = kwargs.get('ins_to_be_evaluated_id', None)
        training_mode = kwargs.get('training_mode', True)
        return self.evaluate(callable_func, ins_to_be_evaluated_id, training_mode)

    def visualize_instance_features_base64(self, mode: str = 'combined') -> str:
        """
        生成实例特征 (无动作轨迹) 的可视化图像，并返回 Base64 编码的 PNG 字符串。

        参数:
            mode (str):
                - 'combined': (默认) 绘制训练实例和待解实例。
                - 'training': 只绘制训练实例 (self.instance_feature)。
                - 'testing':  只绘制待解实例 (self.to_be_solve_ins_feature)。

        返回:
            str: 包含 PNG 图像的 Base64 编码字符串。
        """
        # 需要额外导入 Line2D 来创建自定义图例
        from matplotlib.lines import Line2D

        # 1. 检查 mode 参数
        valid_modes = ['combined', 'training', 'testing']
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {valid_modes}")

        # 2. 初始化 Matplotlib 画布
        fig, ax = plt.subplots(figsize=(12, 9))

        plot_any = False  # 标记是否绘制了任何内容
        legend_elements = []  # 用于动态构建图例

        # 3. 绘制训练实例 (Training Instances)
        if mode in ['combined', 'training']:
            plot_training = False
            for instance_id, feature in self.instance_feature.items():
                if not feature or len(feature) < 2:
                    continue
                plot_any = True
                plot_training = True

                L = len(feature)
                mid_point = L // 2
                x_coords = feature[0: mid_point]
                y_coords = feature[mid_point: L]

                if not x_coords or not y_coords:
                    continue

                ax.plot(x_coords, y_coords, color='blue', alpha=0.4, linestyle=':')
                ax.plot(x_coords[-1], y_coords[-1], 'o', color='blue', markersize=4)
                ax.text(x_coords[-1], y_coords[-1] + 0.05, f'{instance_id}', color='blue',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

            if plot_training:
                legend_elements.append(
                    Line2D([0], [0], color='blue', lw=2, linestyle=':', label='Training Instance Trajectory'))
                legend_elements.append(
                    Line2D([0], [0], marker='o', color='w', label='Training Landing Point (ID)', markerfacecolor='blue',
                           markersize=8))

        # 4. 绘制待解实例 (Testing Instances)
        if mode in ['combined', 'testing']:
            plot_testing = False
            for instance_id, feature in self.to_be_solve_ins_feature.items():
                if not feature or len(feature) < 2:
                    continue
                plot_any = True
                plot_testing = True

                L = len(feature)
                mid_point = L // 2
                x_coords = feature[0: mid_point]
                y_coords = feature[mid_point: L]

                if not x_coords or not y_coords:
                    continue

                ax.plot(x_coords, y_coords, color='orange', alpha=0.4, linestyle=':')
                ax.plot(x_coords[-1], y_coords[-1], 'o', color='orange', markersize=4)
                ax.text(x_coords[-1], y_coords[-1] + 0.05, f'{instance_id}', color='darkorange',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

            if plot_testing:
                legend_elements.append(
                    Line2D([0], [0], color='orange', lw=2, linestyle=':', label='Testing Instance Trajectory'))
                legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Testing Landing Point (ID)',
                                              markerfacecolor='orange', markersize=8))

        # 5. 设置图像美化和信息
        title_suffix = {
            'combined': 'Training & Testing Instances',
            'training': 'Training Instances Only',
            'testing': 'Testing Instances Only'
        }
        ax.set_title(f'Instance Features: No-Action Trajectories\n({title_suffix[mode]})', fontsize=16)
        ax.set_xlabel('X Coordinate (scaled * 10)', fontsize=12)
        ax.set_ylabel('Y Coordinate (scaled * 10)', fontsize=12)

        # 着陆坪
        ax.axhline(0, color='grey', linestyle='--', linewidth=2)
        ax.plot([-2, 2], [0, 0], color='red', linewidth=4)
        legend_elements.append(Line2D([0], [0], color='red', lw=4, label='Landing Pad (y=0, x=[-2, 2])'))

        ax.set_xlim(-10, 10)
        ax.set_ylim(bottom=-1)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 6. 添加图例
        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper right')

        if not plot_any:
            ax.text(0.5, 0.5, f"No instance features found for mode '{mode}'.",
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, fontsize=12, color='red')

        plt.tight_layout()

        # 7. 将图像保存到内存并编码为 Base64
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', bbox_inches='tight')
        plt.close(fig)  # 关闭图像
        img_bytes.seek(0)
        img_base64 = base64.b64encode(img_bytes.read()).decode('utf-8')

        return img_base64

    def show_instance_features(self, mode: str = 'combined'):
        """
        生成实例特征 (无动作轨迹) 的可视化图像，并直接在窗口中显示。

        参数:
            mode (str):
                - 'combined': (默认) 绘制训练实例和待解实例。
                - 'training': 只绘制训练实例 (self.instance_feature)。
                - 'testing':  只绘制待解实例 (self.to_be_solve_ins_feature)。
        """

        # --- 新增：强制切换到交互式后端 ---
        try:
            # 必须在导入 pyplot 之前设置后端
            import matplotlib
            matplotlib.use('TkAgg')  # 尝试使用 'TkAgg' (需要 Tkinter)
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn("'TkAgg' backend not found, trying default interactive backend...")
            # 恢复到 Matplotlib 的默认后端（希望能是交互式的）
            matplotlib.use(matplotlib.get_backend())
            import matplotlib.pyplot as plt
        # --- 结束新增 ---

        from matplotlib.lines import Line2D

        # 1. 检查 mode 参数
        valid_modes = ['combined', 'training', 'testing']
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {valid_modes}")

        # 2. 初始化 Matplotlib 画布
        fig, ax = plt.subplots(figsize=(12, 9))

        plot_any = False  # 标记是否绘制了任何内容
        legend_elements = []  # 用于动态构建图例

        # 3. 绘制训练实例 (Training Instances)
        if mode in ['combined', 'training']:
            plot_training = False
            for instance_id, feature in self.instance_feature.items():
                if not feature or len(feature) < 2:
                    continue
                plot_any = True
                plot_training = True

                L = len(feature)
                mid_point = L // 2
                x_coords = feature[0: mid_point]
                y_coords = feature[mid_point: L]

                if not x_coords or not y_coords:
                    continue

                ax.plot(x_coords, y_coords, color='blue', alpha=0.4, linestyle=':')
                ax.plot(x_coords[-1], y_coords[-1], 'o', color='blue', markersize=4)
                ax.text(x_coords[-1], y_coords[-1] + 0.05, f'{instance_id}', color='blue',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

            if plot_training:
                legend_elements.append(
                    Line2D([0], [0], color='blue', lw=2, linestyle=':', label='Training Instance Trajectory'))
                legend_elements.append(
                    Line2D([0], [0], marker='o', color='w', label='Training Landing Point (ID)', markerfacecolor='blue',
                           markersize=8))

        # 4. 绘制待解实例 (Testing Instances)
        if mode in ['combined', 'testing']:
            plot_testing = False
            for instance_id, feature in self.to_be_solve_ins_feature.items():
                if not feature or len(feature) < 2:
                    continue
                plot_any = True
                plot_testing = True

                L = len(feature)
                mid_point = L // 2
                x_coords = feature[0: mid_point]
                y_coords = feature[mid_point: L]

                if not x_coords or not y_coords:
                    continue

                ax.plot(x_coords, y_coords, color='orange', alpha=0.4, linestyle=':')
                ax.plot(x_coords[-1], y_coords[-1], 'o', color='orange', markersize=4)
                ax.text(x_coords[-1], y_coords[-1] + 0.05, f'{instance_id}', color='darkorange',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

            if plot_testing:
                legend_elements.append(
                    Line2D([0], [0], color='orange', lw=2, linestyle=':', label='Testing Instance Trajectory'))
                legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Testing Landing Point (ID)',
                                              markerfacecolor='orange', markersize=8))

        # 5. 设置图像美化和信息
        title_suffix = {
            'combined': 'Training & Testing Instances',
            'training': 'Training Instances Only',
            'testing': 'Testing Instances Only'
        }
        ax.set_title(f'Instance Features: No-Action Trajectories\n({title_suffix[mode]})', fontsize=16)
        ax.set_xlabel('X Coordinate (scaled * 10)', fontsize=12)
        ax.set_ylabel('Y Coordinate (scaled * 10)', fontsize=12)

        ax.axhline(0, color='grey', linestyle='--', linewidth=2)
        ax.plot([-2, 2], [0, 0], color='red', linewidth=4)
        legend_elements.append(Line2D([0], [0], color='red', lw=4, label='Landing Pad (y=0, x=[-2, 2])'))

        ax.set_xlim(-10, 10)
        ax.set_ylim(bottom=-1)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 6. 添加图例
        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper right')

        if not plot_any:
            ax.text(0.5, 0.5, f"No instance features found for mode '{mode}'.",
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, fontsize=12, color='red')

        plt.tight_layout()

        # 7. 显示图像
        print("Displaying plot window... (Close the window to continue the script)")
        plt.show()

        # 显示后关闭图形，释放内存
        plt.close(fig)

    def show_clustered_features(self, json_file_path: str, data_source: str, cluster_key: str):
        """
        根据 JSON 文件中的聚类/来源分配，可视化实例特征并为每个聚类/来源指定不同颜色。

        这是一个高度灵活的函数，具有两个独立的控制开关：
        1. 画图用的数据 (data_source)
        2. 读的JSON参数 (cluster_key)

        参数:
            json_file_path (str):
                JSON 文件的路径。
                (例如: './log_dir/final_output.json' 或 './log_dir/using_final_results.json')

            data_source (str):
                指定要绘制哪组实例的特征 (数据源)。
                - 'training': 使用 self.instance_feature
                - 'testing':  使用 self.to_be_solve_ins_feature

            cluster_key (str):
                指定从 JSON 中读取哪个键来分配颜色 (聚类/来源)。
                - 'cluster_id_instances' (通常来自训练JSON)
                - 'apply_cluster_of_each_instance' (通常来自使用JSON)
                - 'match_cluster_of_each_instance' (通常来自使用JSON)
        """

        # --- 1. 导入所需库 ---
        import json
        import warnings
        from matplotlib.lines import Line2D
        try:
            import matplotlib
            matplotlib.use('TkAgg')  # 强制使用交互式后端
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn("'TkAgg' backend not found, trying default interactive backend...")
            matplotlib.use(matplotlib.get_backend())
            import matplotlib.pyplot as plt

        # --- 2. 验证输入并选择特征字典 (*** 由 data_source 控制 ***) ---
        if data_source == 'training':
            feature_dict = self.instance_feature
        elif data_source == 'testing':
            feature_dict = self.to_be_solve_ins_feature
        else:
            raise ValueError(f"Invalid data_source '{data_source}'. Must be 'training' or 'testing'.")

        if not feature_dict:
            warnings.warn(f"No features found for data_source '{data_source}'. Nothing to plot.")
            return

        # --- 3. 读取 JSON 并提取聚类信息 (*** 由 cluster_key 控制 ***) ---
        cluster_assignments_raw = None

        try:
            with open(json_file_path, 'r') as f:
                data = json.load(f)

            # 验证 cluster_key
            valid_keys = ['cluster_id_instances', 'apply_cluster_of_each_instance', 'match_cluster_of_each_instance']
            if cluster_key not in valid_keys:
                raise ValueError(f"Invalid cluster_key '{cluster_key}'. Must be one of {valid_keys}")

            # *** 使用 cluster_key 参数动态读取
            cluster_assignments_raw = data.get(cluster_key)

            if not cluster_assignments_raw:
                print(f"Error: Key '{cluster_key}' not found or is empty in {json_file_path}.")
                return

            # --- 统一数据结构 ---
            cluster_assignments = {}
            for key, id_list in cluster_assignments_raw.items():
                try:
                    cluster_assignments[str(key)] = [int(instance_id) for instance_id in id_list]
                except (ValueError, TypeError) as e:
                    warnings.warn(f"Skipping cluster '{key}'. Could not convert instance IDs to int: {e}")

            if not cluster_assignments:
                print("Error: No valid cluster assignments found after processing.")
                return

        except FileNotFoundError:
            print(f"Error: JSON file not found at {json_file_path}")
            return
        except Exception as e:
            print(f"Error reading or parsing JSON file: {e}")
            traceback.print_exc()
            return

        # --- 4. 分配颜色 (*** 逻辑已重写为 V4 稳定规则 ***) ---
        preset_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
            '#e377c2', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78',
            '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2', '#dbdb8d',
            '#9edae5', '#a55194', '#393b79'
        ]
        color_map = {}
        legend_elements = []

        # 灰色用于所有“其他”键
        DEFAULT_OTHER_COLOR = '#7f7f7f'

        all_cluster_keys = sorted(cluster_assignments.keys())

        for cluster_key in all_cluster_keys:
            color = ''
            label = f'Cluster: {cluster_key}'

            if cluster_key == 'main':
                # 规则 1: 'main' 是 黑色
                color = 'black'
            elif cluster_key.isdigit():
                # 规则 2: 数字键使用其数字作为索引
                cluster_num = int(cluster_key)
                index = cluster_num % len(preset_colors)
                color = preset_colors[index]
            else:
                # 规则 3: 其他所有键 (none, brute_force_best, etc.) 都是灰色
                color = DEFAULT_OTHER_COLOR

            # 只有当颜色还未被分配时才添加图例（防止 'none' 和 'brute_force' 都被设为灰色时重复）
            if color not in color_map.values() or color == 'black':
                legend_elements.append(Line2D([0], [0], color=color, lw=2, label=label))
            elif color == DEFAULT_OTHER_COLOR and not any(
                    l.get_label() == 'Cluster: Other (grey)' for l in legend_elements):
                # 为所有灰色键创建一个统一的图例
                legend_elements.append(Line2D([0], [0], color=color, lw=2, label='Cluster: Other (grey)'))

            color_map[cluster_key] = color

        legend_elements.sort(key=lambda x: x.get_label())
        # --- 5. 反转映射：{id: color} ---
        # (此部分逻辑不变)
        instance_to_color_map = {}
        for cluster_key, instance_list in cluster_assignments.items():
            color = color_map[cluster_key]
            for instance_id in instance_list:
                instance_to_color_map[instance_id] = color

        # --- 6. 开始绘图 (*** 已更新为线图 ***) ---
        fig, ax = plt.subplots(figsize=(12, 9))
        plot_any = False

        # 遍历我们选择的特征字典 (training or testing)
        for instance_id, feature in feature_dict.items():
            plot_color = instance_to_color_map.get(instance_id)
            if plot_color is None: continue
            if not feature or len(feature) < 2: continue
            plot_any = True

            L = len(feature);
            mid_point = L // 2
            x_coords = feature[0: mid_point];
            y_coords = feature[mid_point: L]
            if not x_coords or not y_coords: continue

            # *** 修改为线图 (linestyle='-') ***
            ax.plot(x_coords, y_coords, color=plot_color, alpha=0.6, linestyle='-')

            # (可选) 如果你还想要落点圆圈，取消下面这行的注释
            # ax.plot(x_coords[-1], y_coords[-1], 'o', color=plot_color, markersize=4)

            # 标注ID
            ax.text(x_coords[-1], y_coords[-1] + 0.05, f'{instance_id}', color=plot_color,
                    ha='center', va='bottom', fontsize=7, fontweight='bold')

        # --- 7. 设置图像美化和信息 (*** 标题已更新 ***) ---
        ax.set_title(
            f'Clustered Instance Features\n'
            f'Data Source: "{data_source}" | Cluster Key: "{cluster_key}"\n'
            f'File: {json_file_path}',
            fontsize=14
        )
        ax.set_xlabel('X Coordinate (scaled * 10)', fontsize=12)
        ax.set_ylabel('Y Coordinate (scaled * 10)', fontsize=12)

        ax.axhline(0, color='grey', linestyle='--', linewidth=2)
        ax.plot([-2, 2], [0, 0], color='red', linewidth=4)
        legend_elements.append(Line2D([0], [0], color='red', lw=4, label='Landing Pad'))

        ax.set_xlim(-10, 10);
        ax.set_ylim(bottom=-1)
        ax.grid(True, linestyle=':', alpha=0.6)

        # 8. 添加图例
        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1.0))

        if not plot_any:
            ax.text(0.5, 0.5,
                    f"No instances from '{data_source}' feature set\nwere found in the JSON cluster map (Key: {cluster_key}).",
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes, fontsize=12, color='red')

        plt.tight_layout(rect=[0, 0, 0.85, 1])  # 为外部图例留出空间

        # 9. 显示图像
        print(
            f"Displaying clustered plot window...\n  Data Source: '{data_source}'\n  Cluster Key: '{cluster_key}'\n(Close the window to continue the script)")
        plt.show()

        plt.close(fig)


if __name__ == '__main__':
    # Training
    seeds = [i for i in range(20)]
    instance_set = {}
    for id, seed in enumerate(seeds):
        instance_set[id] = seed
    algo_seed_path = './init_pop_size16.json'

    # Using
    using_algo_designed_path = ""
    Using_seeds = [i for i in range(20, 60)]
    # Using_seeds = seeds
    ins_to_be_solve_set = {}
    for id, seed in enumerate(Using_seeds):
        ins_to_be_solve_set[id] = seed

    run_mode = 'Combined'
    task = MoonLanderEvaluation(whocall='dyca', instance_set=instance_set, run_mode=run_mode,
                                ins_to_be_solve_set=ins_to_be_solve_set)

    # --- (新功能) 调用 show_clustered_features ---
    import os

    print("\nGenerating CLUSTERED feature visualization...")

    # !!! 警告: 你必须修改这些路径 !!!
    # 路径1: 训练JSON (包含 'cluster_id_instances')
    training_json_path = r'C:\0_QL_work\015_DyEvo\DyEvo\develop_text\logs\20251105_233651\designed_result\final_output.json'  # <--- 修改这里

    # 路径2: 使用JSON (包含 'apply_cluster_of_each_instance')
    using_json_path_training = r'C:\0_QL_work\015_DyEvo\DyEvo\develop_text\logs\20251105_233651\using\20251106_220307_U\using_final_output.json'
    using_json_path_testing = r'C:\0_QL_work\015_DyEvo\DyEvo\develop_text\logs\20251105_233651\using\20251106_220114_U\using_final_output.json'  # <--- 修改这里

    # --- 调用 show_instance_features ---
    print("Generating instance feature visualization...")

    try:
        plot_mode = 'combined'

        '''
        - 'combined': (默认) 绘制训练实例和待解实例。
        - 'training': 只绘制训练实例 (self.instance_feature)。
        - 'testing':  只绘制待解实例 (self.to_be_solve_ins_feature)。
        '''

        print(f"Generating plot for mode: '{plot_mode}'...")

        # 调用这个更新后的 show 函数
        task.show_instance_features(mode=plot_mode)

        print("Plot window closed.")

    except Exception as e:
        print(f"Failed to generate feature visualization: {e}")
        traceback.print_exc()

    # --- 示例 1: 查看 "training" 数据的 "训练聚类" 结果 ---
    try:
        if os.path.exists(training_json_path):
            task.show_clustered_features(
                json_file_path=training_json_path,
                data_source='training',  # <--- 数据
                cluster_key='cluster_id_instances'  # 训练数据被分类的情况
            )
            print("Training clustered plot window closed.")
        else:
            print(f"Warning: Training JSON file not found at {training_json_path}. Skipping plot 1.")
    except Exception as e:
        print(f"Failed to generate plot 1: {e}")

    try:        # 在训练集上main的作用如何？
        if os.path.exists(training_json_path):
            task.show_clustered_features(
                json_file_path=using_json_path_training,
                data_source='training',  # <--- 数据
                cluster_key='apply_cluster_of_each_instance'  # 训练数据应用的时候最终用的cluster
            )
            print("Training clustered plot window closed.")
        else:
            print(f"Warning: Training JSON file not found at {training_json_path}. Skipping plot 1.")
    except Exception as e:
        print(f"Failed to generate plot 1: {e}")

    # --- 示例 2: 查看 "testing" 数据的 "实际应用" 结果 (最常用) ---
    try:
        if os.path.exists(using_json_path_testing):
            task.show_clustered_features(
                json_file_path=using_json_path_testing,
                data_source='testing',  # <--- 数据
                cluster_key='apply_cluster_of_each_instance'  # 得到结果的最终用的cluster
            )
            print("Testing 'apply' plot window closed.")
        else:
            print(f"Warning: Using JSON file not found at {using_json_path_testing}. Skipping plot 2.")
    except Exception as e:
        print(f"Failed to generate plot 2: {e}")

    # --- 示例 3: 查看 "testing" 数据的 "KNN预测" 结果 (用于分析) ---
    try:
        if os.path.exists(using_json_path_testing):
            task.show_clustered_features(
                json_file_path=using_json_path_testing,
                data_source='testing',  # <--- 数据
                cluster_key='match_cluster_of_each_instance'  # 匹配到的cluster
            )
            print("Testing 'match' plot window closed.")
        else:
            print(f"Warning: Using JSON file not found at {using_json_path_testing}. Skipping plot 3.")
    except Exception as e:
        print(f"Failed to generate plot 3: {e}")

    print("Initialization complete.")
    print('aaa')
