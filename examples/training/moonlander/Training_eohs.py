import sys

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.machine_learning.moon_lander import MoonLanderEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.eohs import EoHS, EoHSProfiler


def main():
    llm = HttpsApi(host='api.bltcy.ai',  # your host endpoint, e.g., api.openai.com/v1/completions, api.deepseek.com
                   key='sk-0hCjhh3wBUP7H2TQF9B6D290Ee604cAc88633dDc5f68B0Ed',  # your key, e.g., sk-abcdefghijklmn
                   model='gpt-4o-mini',  # your llm, e.g., gpt-3.5-turbo, deepseek-chat
                   timeout=120)

    # Training
    # seeds = [i for i in range(20)]
    seeds = [6, 9, 17, 29, 57,  # 全分布
             44, 18, 69, 26, 68,
             65, 23, 51, 93, 16,
             87, 92, 90, 22, 73,
             60, 10, 19, 97, 11,
             14, 99, 98, 8, 28,
             43, 56, 89, 15, 74]
    instance_set = {}
    for id, seed in enumerate(seeds):
        instance_set[id] = seed
    algo_seed_path = './init_seed_for_all.json'
    # algo_seed_path = ''

    # Using
    using_algo_designed_path = ""
    Using_seeds = [i for i in range(100, 150)]
    # Using_seeds = seeds
    ins_to_be_solve_set = {}
    for id, seed in enumerate(Using_seeds):
        ins_to_be_solve_set[id] = seed


    run_mode = 'Training'  # Training, Using, Combined
    task = MoonLanderEvaluation(whocall='eohs', instance_set=instance_set, run_mode=run_mode,
                                ins_to_be_solve_set=ins_to_be_solve_set, feature_pipeline=None)

    method = EoHS(llm=llm,
                  profiler=EoHSProfiler(log_dir='logs/eohs', log_style='simple', run_mode=run_mode,
                                               using_algo_designed_path=using_algo_designed_path),
                  evaluation=task,
                  local_algo_base=algo_seed_path,
                  max_sample_nums=2000,
                  max_generations=None,
                  pop_size=10,
                  num_samplers=8,
                  num_evaluators=8,
                  debug_mode=False,
                  multi_thread_or_process_eval='process', )

    method.run(mode=run_mode)


if __name__ == '__main__':
    main()
