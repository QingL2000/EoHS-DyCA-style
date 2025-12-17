# Module Name: EoHS
# Last Revision: 2025/11/01
# This file is part of the LLM4AD project (https://github.com/Optima-CityU/llm4ad).
#
# Reference:
#   - Fei Liu, Yilu Liu, Qingfu Zhang, Tong Xialiang, Mingxuan Yuan.
#       "EoH-S: Evolution of Heuristic Set using LLMs for Automated Heuristic Design"
#       The Fortieth AAAI Conference on Artificial Intelligence (AAAI). 2026.
#
# ------------------------------- Copyright --------------------------------
# Copyright (c) 2025 Optima Group.
#
# Permission is granted to use the LLM4AD platform for research purposes.
# All publications, software, or other works that utilize this platform
# or any part of its codebase must acknowledge the use of "LLM4AD" and
# cite the following reference:
#
# Fei Liu, Rui Zhang, Zhuoliang Xie, Rui Sun, Kai Li, Xi Lin, Zhenkun Wang,
# Zhichao Lu, and Qingfu Zhang, "LLM4AD: A Platform for Algorithm Design
# with Large Language Model," arXiv preprint arXiv:2412.17287 (2024).
#
# For inquiries regarding commercial use or licensing, please contact
# http://www.llm4ad.com/contact.html
# --------------------------------------------------------------------------

from __future__ import annotations

import concurrent.futures
import time
import traceback
from threading import Thread
from typing import Optional, Literal

import numpy as np
from numpy.ma.extras import apply_along_axis

from .population import Population
from .profiler import EoHSProfiler
from .prompt import EoHSPrompt
from .sampler import EoHSSampler
from ...base import (
    Evaluation, LLM, Function, Program, TextFunctionProgramConverter, SecureEvaluator
)
from ...tools.profiler import ProfilerBase
import json
import os
import re


class EoHS:
    def __init__(self,
                 llm: LLM,
                 evaluation: Evaluation,
                 profiler: ProfilerBase = None,
                 max_generations: Optional[int] = None,
                 max_sample_nums: Optional[int] = 100,
                 stage1_ratio: Optional[float] = 0.2,
                 top_k: Optional[int] = 5,
                 pop_size: Optional[int] = 5,
                 selection_num=2,
                 use_c_operator: bool = True,
                 use_m1_operator: bool = True,
                 use_complementary_management: bool = True,
                 num_samplers: int = 1,
                 num_evaluators: int = 1,
                 local_algo_base="",
                 *,
                 resume_mode: bool = False,
                 debug_mode: bool = False,
                 multi_thread_or_process_eval: Literal['thread', 'process'] = 'thread',
                 **kwargs):
        """Evolutionary of Heuristics.
        Args:
            llm             : an instance of 'llm4ad.base.LLM', which provides the way to query LLM.
            evaluation      : an instance of 'llm4ad.base.Evaluator', which defines the way to calculate the score of a generated function.
            profiler        : an instance of 'llm4ad.method.eoh.EoHSProfiler'. If you do not want to use it, you can pass a 'None'.
            max_generations : terminate after evolving 'max_generations' generations or reach 'max_sample_nums',
                              pass 'None' to disable this termination condition.
            max_sample_nums : terminate after evaluating max_sample_nums functions (no matter the function is valid or not) or reach 'max_generations',
                              pass 'None' to disable this termination condition.
            pop_size        : population size, if set to 'None', EoH will automatically adjust this parameter.
            selection_num   : number of selected individuals while crossover.
            use_c_operator: if use complementary search operator.
            use_m1_operator: if use local search operator.
            use_complementary_management: if use complementary population management.
            resume_mode     : in resume_mode, randsample will not evaluate the template_program, and will skip the init process. TODO: More detailed usage.
            debug_mode      : if set to True, we will print detailed information.
            multi_thread_or_process_eval: use 'concurrent.futures.ThreadPoolExecutor' or 'concurrent.futures.ProcessPoolExecutor' for the usage of
                multi-core CPU while evaluation. Please note that both settings can leverage multi-core CPU. As a result on my personal computer (Mac OS, Intel chip),
                setting this parameter to 'process' will faster than 'thread'. However, I do not sure if this happens on all platform so I set the default to 'thread'.
                Please note that there is one case that cannot utilize multi-core CPU: if you set 'safe_evaluate' argument in 'evaluator' to 'False',
                and you set this argument to 'thread'.
            **kwargs                    : some args pass to 'llm4ad.base.SecureEvaluator'. Such as 'fork_proc'.
        """
        self.evaluation_object = evaluation
        self._template_program_str = evaluation.template_program
        self._task_description_str = evaluation.task_description
        self._max_generations = max_generations
        self._max_sample_nums = max_sample_nums
        self._stage1_ratio = stage1_ratio
        self._pop_size = pop_size
        self._selection_num = selection_num
        self._use_m1_operator = use_m1_operator
        self._use_c_operator = use_c_operator
        self._use_complementary_management = use_complementary_management
        self._top_k = pop_size # do not use top_k filtering in EoHS

        # samplers and evaluators
        self._num_samplers = num_samplers
        self._num_evaluators = num_evaluators
        self._resume_mode = resume_mode
        self._debug_mode = debug_mode
        llm.debug_mode = debug_mode
        self._multi_thread_or_process_eval = multi_thread_or_process_eval
        self.local_algo_base = local_algo_base

        # function to be evolved
        self._function_to_evolve: Function = TextFunctionProgramConverter.text_to_function(self._template_program_str)
        self._function_to_evolve_name: str = self._function_to_evolve.name
        self._template_program: Program = TextFunctionProgramConverter.text_to_program(self._template_program_str)

        # adjust population size
        self._adjust_pop_size()

        # population, sampler, and evaluator
        self._population = Population(pop_size=self._pop_size,top_k=self._top_k)
        self._sampler = EoHSSampler(llm, self._template_program_str)
        self._evaluator = SecureEvaluator(evaluation, debug_mode=debug_mode, **kwargs)
        self._profiler = profiler

        # statistics
        self._tot_sample_nums = 0

        # reset _initial_sample_nums_max
        self._initial_sample_nums_max = min(
            self._max_sample_nums,
            2 * self._pop_size
        )

        # multi-thread executor for evaluation
        assert multi_thread_or_process_eval in ['thread', 'process']
        if multi_thread_or_process_eval == 'thread':
            self._evaluation_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=num_evaluators
            )
        else:
            self._evaluation_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=num_evaluators
            )

        # pass parameters to profiler
        if profiler is not None:
            self._profiler.record_parameters(llm, evaluation, self)  # ZL: necessary

    def _adjust_pop_size(self):
        # adjust population size
        if self._max_sample_nums >= 10000:
            if self._pop_size is None:
                self._pop_size = 40
            elif abs(self._pop_size - 40) > 20:
                print(f'Warning: population size {self._pop_size} '
                      f'is not suitable, please reset it to 40.')
        elif self._max_sample_nums >= 1000:
            if self._pop_size is None:
                self._pop_size = 20
            elif abs(self._pop_size - 20) > 10:
                print(f'Warning: population size {self._pop_size} '
                      f'is not suitable, please reset it to 20.')
        elif self._max_sample_nums >= 200:
            if self._pop_size is None:
                self._pop_size = 10
            elif abs(self._pop_size - 10) > 5:
                print(f'Warning: population size {self._pop_size} '
                      f'is not suitable, please reset it to 10.')
        else:
            if self._pop_size is None:
                self._pop_size = 5
            elif abs(self._pop_size - 5) > 5:
                print(f'Warning: population size {self._pop_size} '
                      f'is not suitable, please reset it to 5.')

    def _sample_evaluate_register(self, prompt, operator):
        """Perform following steps:
        1. Sample an algorithm using the given prompt.
        2. Evaluate it by submitting to the process/thread pool, and get the results.
        3. Add the function to the population and register it to the profiler.
        """

        sample_start = time.time()
        thought, func = self._sampler.get_thought_and_function(prompt)
        sample_time = time.time() - sample_start
        if thought is None or func is None:
            print('error: thought is None or func is None')
            if thought is None:
                print('error-level 2: thought is None')
            if func is None:
                print('error-level 2: func is None')
            return
        # convert to Program instance
        program = TextFunctionProgramConverter.function_to_program(func, self._template_program)
        if program is None:
            return
        # evaluate
        score, eval_time = self._evaluation_executor.submit(
            self._evaluator.evaluate_program_record_time,
            program
        ).result()

        if score is None:
            func.score = None
            func.all_ins_performance = None
            func.ave_score = None
        else:
            _list_score, _all_ins_performance = score
            func.score = _list_score
            func.all_ins_performance = _all_ins_performance
            func.ave_score = np.average(_list_score)

        func.operator = operator
        func.evaluate_time = eval_time
        func.algorithm = thought
        func.sample_time = sample_time
        if self._profiler is not None:
            # print("============")
            # print(func)
            self._profiler.register_function(func)
            if isinstance(self._profiler, EoHSProfiler):
                # print("============")
                # print("EoHSProfiler")
                self._profiler.register_population(self._population)
                #self._profiler.register_cluster(self._population._clusters)
            self._tot_sample_nums += 1

        # register to the population
        print(f"total samples: {self._tot_sample_nums}, threshold: {self._stage1_ratio * self._max_sample_nums}, generation: {self._population._generation}")

        if self._use_complementary_management:
            self._population.register_function_set(func)
        else:
            self._population.register_function(func)


    def _continue_loop(self) -> bool:
        if self._max_generations is None and self._max_sample_nums is None:
            return True
        elif self._max_generations is not None and self._max_sample_nums is None:
            return self._population.generation < self._max_generations
        elif self._max_generations is None and self._max_sample_nums is not None:
            return self._tot_sample_nums < self._max_sample_nums
        else:
            return (self._population.generation < self._max_generations
                    and self._tot_sample_nums < self._max_sample_nums)

    def _iteratively_use_eoh_operator(self):
        while self._continue_loop():
            try:
                # get a new func using e1
                if self._use_c_operator:
                    indivs = self._population.select_complementary_pair()
                    prompt = EoHSPrompt.get_prompt_e1(self._task_description_str, indivs, self._function_to_evolve)
                    if self._debug_mode:
                        print(f'E1 Prompt: {prompt}')
                    self._sample_evaluate_register(prompt, operator='c_operator')
                    if not self._continue_loop():
                        break
                # else:
                #     indivs = self._population.selection_from_k(self._selection_num,)
                #     prompt = EoHSPrompt.get_prompt_e1(self._task_description_str, indivs, self._function_to_evolve)
                #     if self._debug_mode:
                #         print(f'E1 Prompt: {prompt}')
                #     self._sample_evaluate_register(prompt)
                #     if not self._continue_loop():
                #         break
                # get a new func using m1
                if self._use_m1_operator:
                    indiv = self._population.selection()
                    prompt = EoHSPrompt.get_prompt_m1(self._task_description_str, indiv, self._function_to_evolve)
                    if self._debug_mode:
                        print(f'M1 Prompt: {prompt}')
                    self._sample_evaluate_register(prompt, operator='m1_operator')
                    if not self._continue_loop():
                        break

                if not self._use_c_operator and not self._use_m1_operator:
                    print("No operator used !")
                    break

            except KeyboardInterrupt:
                break
            except Exception as e:
                if self._debug_mode:
                    traceback.print_exc()
                    exit()
                continue

        # shutdown evaluation_executor
        try:
            self._evaluation_executor.shutdown(cancel_futures=True)
        except:
            pass

    def _iteratively_init_population(self):
        """Let a thread repeat {sample -> evaluate -> register to population}
        to initialize a population.
        """
        while self._population.generation == 0:
            try:
                # get a new func using i1
                prompt = EoHSPrompt.get_prompt_i1(self._task_description_str, self._function_to_evolve)
                if self._debug_mode:
                    print(f'I1 Prompt: {prompt}')
                self._sample_evaluate_register(prompt, operator='init')
                if self._tot_sample_nums >= self._initial_sample_nums_max:
                    # print(f'Warning: Initialization not accomplished in {self._initial_sample_nums_max} samples !!!')
                    print(f'Note: During initialization, EoH gets {len(self._population) + len(self._population._next_gen_pop)} algorithms '
                          f'after {self._initial_sample_nums_max} trails.')
                    break
            except Exception:
                if self._debug_mode:
                    traceback.print_exc()
                    exit()
                continue

    def _multi_threaded_sampling(self, fn: callable, *args, **kwargs):
        """Execute `fn` using multithreading.
        In EoH, `fn` can be `self._iteratively_init_population` or `self._iteratively_use_eoh_operator`.
        """
        # threads for sampling
        sampler_threads = [
            Thread(target=fn, args=args, kwargs=kwargs)
            for _ in range(self._num_samplers)
        ]
        for t in sampler_threads:
            t.start()
        for t in sampler_threads:
            t.join()

    def run(self, mode: str = 'Training'):
        if mode == 'Training':
            self.training_flow()
        elif mode == 'Using':
            self.using_flow()

    def using_flow(self, worst_case_percent=10):
        print(f"🔍 Loading model from {self._profiler._log_dir}...")
        designed_results_path = os.path.join(self._profiler._log_dir, 'population')
        # 1. Define the pattern to match 'pop_X.json' and capture 'X'
        pattern = re.compile(r'^pop_(\d+)\.json$')

        max_x = -1
        latest_file = None

        # 2. Check if the directory exists
        if not os.path.isdir(designed_results_path):
            print(f"Error: Directory not found: {designed_results_path}")
            return  # Or raise an Exception

        # 3. Iterate over files in the directory
        for filename in os.listdir(designed_results_path):
            match = pattern.match(filename)

            # 4. If the filename matches
            if match:
                # Extract the number (group 1) and convert to int
                current_x = int(match.group(1))

                # 5. Check if it's the largest number found so far
                if current_x > max_x:
                    max_x = current_x
                    latest_file = filename

        # 6. Check if any matching file was found
        if latest_file is None:
            print(f"Error: No 'pop_x.json' files found in {designed_results_path}")
            return  # Or raise an Exception

        # 7. Construct the full path to the correct file
        full_path_to_file = os.path.join(designed_results_path, latest_file)
        print(f"Found latest file: {full_path_to_file}")

        # --- End of new logic ---

        # The '?' is replaced with the variable 'full_path_to_file'
        with open(full_path_to_file, 'r') as f:
            trained_data = json.load(f)

        using_time_start = time.time()
        print("💪 [Brute Force Mode] Evaluating all unique algorithms on each instance...")

        print(f"   -> Found {len(trained_data)} unique algorithms to test.")
        ins_to_be_solve_set = self.evaluation_object.ins_to_be_solve_set
        ins_to_be_solve_id_set = [id for id in ins_to_be_solve_set.keys()]

        final_results = {}
        all_scores = []

        # --- b. 遍历每个实例，并用所有算法进行测试 ---
        for instance_id in ins_to_be_solve_id_set:
            print(f"\n[Brute Force] Solving new instance: {instance_id}")
            best_algo_for_instance = None
            best_score_for_instance = float('-inf')
            best_perf_for_instance = None

            for i, algo_json in enumerate(trained_data):
                print(f"  -> Testing algorithm {i + 1}/{len(trained_data)}...", end='\r')
                try:
                    program = TextFunctionProgramConverter.function_to_program(algo_json['function'],
                                                                               self._template_program)
                    func = TextFunctionProgramConverter.text_to_function(str(program))
                    eval_result_list, eval_result = self._evaluator._evaluate(str(program), func.name,
                                                            ins_to_be_evaluated_id=(instance_id,),
                                                            training_mode=False)

                    score = eval_result.get(instance_id, {}).get('score',float('-inf'))     # TODO
                    print(f'{i} score is ', score)
                    if score is not None and score > best_score_for_instance:
                        print(f'Update! ---', score)
                        best_score_for_instance = score
                        best_algo_for_instance = algo_json
                        best_perf_for_instance = eval_result[instance_id]
                except Exception as e:
                    print(f"\n      -> ❌ Error evaluating algorithm on instance {instance_id}: {e}")
            print()  # 换行

            if best_algo_for_instance:
                print(
                    f"   -> ✅ Best score found: {best_score_for_instance:.4f}")
                final_results[instance_id] = {
                    'algorithm': best_algo_for_instance['algorithm'],
                    'function': best_algo_for_instance['function'],
                    'score': best_perf_for_instance.get('score'),
                }
                if best_perf_for_instance.get('score') is not None:
                    all_scores.append(best_perf_for_instance['score'])
            else:
                final_results[instance_id] = {'score': None, 'evaluate_time': None}
                print(f"   -> ⚠️ Warning: No algorithm produced a valid score for instance {instance_id}.")

        # ===================================================================
        # FINALIZE: 计算最终统计数据并保存
        # ===================================================================
        valid_scores = [s for s in all_scores if s is not None]

        if valid_scores:
            final_results['sum_score_of_all_instances'] = sum(valid_scores)
            final_results['average_score_of_all_instances'] = sum(valid_scores) / len(valid_scores)
        else:
            final_results['sum_score_of_all_instances'] = None
            final_results['average_score_of_all_instances'] = None

        final_results['each_result'] = all_scores

        # ===================================================================
        # [插入的新逻辑] 统计 Worst-Case (Bottom K%)
        # ===================================================================

        # 1. 提取 (Instance ID, Score) 对，仅针对已解决的实例
        id_score_pairs = []
        for k, v in final_results.items():
            # 过滤掉非实例的 key (比如 'origin_statistics')，且必须有分数
            if isinstance(k, int) and isinstance(v, dict) and v.get('score') is not None:
                id_score_pairs.append((k, v['score']))

        # 2. 排序：从小到大 (分数越低越差)
        id_score_pairs.sort(key=lambda x: x[1])

        # 3. 计算需要截取的数量
        total_valid_count = len(id_score_pairs)
        # 计算数量，比如 100个实例 * 0.1 = 10个
        cutoff_count = int(total_valid_count * (worst_case_percent / 100.0))

        # [可选优化] 如果按比例算出来是0，但确实有数据（例如一共5个实例，10%是0.5），
        # 我们可以强制至少记录最差的那 1 个，方便排查。如果不需要强制，可以去掉这行 if。
        if cutoff_count == 0 and total_valid_count > 0:
            cutoff_count = 1

        # 4. 截取 Bottom K%
        worst_cases = id_score_pairs[:cutoff_count]

        # 5. 提取 ID 和 计算均值
        worst_instance_ids = [pair[0] for pair in worst_cases]
        worst_scores_values = [pair[1] for pair in worst_cases]

        worst_avg_score = sum(worst_scores_values) / len(worst_scores_values) if worst_scores_values else None

        print(f"\n📉 [Worst-Case Stats] Bottom {worst_case_percent}% (Count: {len(worst_cases)}):")
        print(f"   -> Average Score: {worst_avg_score}")
        print(f"   -> Instance IDs: {worst_instance_ids}")

        # 6. 保存到 final_results
        final_results['worst_case_stats'] = {
            'percent_threshold': worst_case_percent,
            'count': len(worst_cases),
            'average_score': worst_avg_score,
            'instance_ids': worst_instance_ids,
            'scores': worst_scores_values  # 如果你想记录具体的分数列表
        }

        # ===================================================================
        # [插入结束]
        # ===================================================================


        using_time_end = time.time()
        final_results['running_time'] = using_time_end - using_time_start
        print(f"Running time: {final_results['running_time']} seconds e.g. {final_results['running_time'] / 60} mins")

        # 调用 Profiler 保存最终结果
        if self._profiler:
            self._profiler.using_final(final_results=final_results)
        print(f"\n💡 Using Mode finished.")

        print(
            f'There are {len(ins_to_be_solve_set)} instances to solve. \nSuccessfully solved {len(valid_scores)} instances, with an average score of {final_results["average_score_of_all_instances"]}.')

    def init_from_local_algo_base(self):
        if os.path.exists(self.local_algo_base):
            # 打开并读取JSON文件
            with open(self.local_algo_base, 'r', encoding='utf-8') as file:
                seeds = json.load(file)
        else:
            print(
                f"\033[91mWarning: File {self.local_algo_base} does not exist, directly starting LLM-based algorithm initialization\033[0m")
            return


        for seed_individual in seeds:
            seed_str = seed_individual['function']
            program = TextFunctionProgramConverter.function_to_program(seed_str, self._template_program)
            program_str = str(program)
            func = TextFunctionProgramConverter.text_to_function(program_str)

            score, eval_time = self._evaluation_executor.submit(
                self._evaluator.evaluate_program_record_time,
                program
            ).result()

            if score is None:
                func.score = None
                func.all_ins_performance = None
                func.ave_score = None
            else:
                _list_score, _all_ins_performance = score
                func.score = _list_score
                func.all_ins_performance = _all_ins_performance
                func.ave_score = np.average(_list_score)

            func.operator = 'init'
            func.evaluate_time = eval_time
            func.algorithm = seed_individual['algorithm']
            func.sample_time = None

            if self._profiler is not None:
                # print("============")
                # print(func)
                self._profiler.register_function(func)
                if isinstance(self._profiler, EoHSProfiler):
                    # print("============")
                    # print("EoHSProfiler")
                    self._profiler.register_population(self._population)
                    # self._profiler.register_cluster(self._population._clusters)
                self._tot_sample_nums += 1

            # register to the population
            print(
                f"total samples: {self._tot_sample_nums}, threshold: {self._stage1_ratio * self._max_sample_nums}, generation: {self._population._generation}")

            if self._use_complementary_management:
                self._population.register_function_set(func)
            else:
                self._population.register_function(func)

    def training_flow(self):
        # if not self._resume_mode:
        #     # do initialization
        #     self._multi_threaded_sampling(self._iteratively_init_population)
        #     self._population.survival()
            # terminate searching if
            # if len(self._population) < self._selection_num:
            #     print(f'The search is terminated since EoH unable to obtain {self._selection_num} feasible algorithms during initialization. '
            #           f'Please increase the `initial_sample_nums_max` argument (currently {self._initial_sample_nums_max}). '
            #           f'Please also check your evaluation implementation and LLM implementation.')
            #     return

        if not self._resume_mode:
            if self.local_algo_base != "":
                print("🌱 Initializing population from database...")
                self.init_from_local_algo_base()

            if self._population.generation == 0:
                print("🌱 Initializing population by LLM...")
                # self._multi_threaded_sampling(self._iteratively_init_population, init_mode=True)
                self._multi_threaded_sampling(self._iteratively_init_population)

            self._population.survival()

        print()
        print('+++++++++++++++')
        print("🧬 Starting evolutionary training pipeline...")
        print('+++++++++++++++')
        print()

        # evolutionary search
        self._multi_threaded_sampling(self._iteratively_use_eoh_operator)

        # finish
        if self._profiler is not None:
            self._profiler.finish()
