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
    seeds = [i for i in range(20)]
    instance_set = {}
    for id, seed in enumerate(seeds):
        instance_set[id] = seed
    algo_seed_path = './init_pop_size6.json'
    # algo_seed_path = ''

    # Using
    using_algo_designed_path = "20251123_175648_Problem_EoH"
    Using_seeds = [i for i in range(20, 60)]
    # Using_seeds = seeds
    ins_to_be_solve_set = {}
    for id, seed in enumerate(Using_seeds):
        ins_to_be_solve_set[id] = seed


    run_mode = 'Using'  # Training, Using, Combined
    task = MoonLanderEvaluation(whocall='eohs', instance_set=instance_set, run_mode=run_mode,
                                ins_to_be_solve_set=ins_to_be_solve_set, feature_pipeline=None)

    method = EoHS(llm=llm,
                  profiler=EoHSProfiler(log_dir='logs/eohs', log_style='complex', run_mode=run_mode,
                                               using_algo_designed_path=using_algo_designed_path),
                  evaluation=task,
                  max_sample_nums=50,
                  max_generations=None,
                  pop_size=10,
                  num_samplers=8,
                  num_evaluators=8,
                  debug_mode=False,
                  multi_thread_or_process_eval='process', )

    method.run(mode=run_mode)


if __name__ == '__main__':
    main()
