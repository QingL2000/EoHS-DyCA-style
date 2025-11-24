import sys

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.tsp_construct_set import TSPSEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.eohs import EoHS, EoHSProfiler


def main():
    run_mode = 'Training'  # Training, Using, Combined
    using_algo_designed_path = "20251123_222934_Problem_EoH"

    task = TSPSEvaluation(
        timeout_seconds=120,
        run_mode=run_mode,
        training_dataset_path_list=['./dataset_tsp_3_0.03_32_training.pkl', './dataset_tsp_3_0.07_32_training.pkl',
                                    './dataset_tsp_10_0.03_32_training.pkl', './dataset_tsp_10_0.07_32_training.pkl'],
        testing_dataset='./dataset_tsp_10_0.07_32_training.pkl',
        whocall='eohs')

    llm = HttpsApi(host='api.bltcy.ai',  # your host endpoint, e.g., api.openai.com/v1/completions, api.deepseek.com
                   key='sk-0hCjhh3wBUP7H2TQF9B6D290Ee604cAc88633dDc5f68B0Ed',  # your key, e.g., sk-abcdefghijklmn
                   model='gpt-4o-mini',  # your llm, e.g., gpt-3.5-turbo, deepseek-chat
                   timeout=120)

    method = EoHS(llm=llm,
                  profiler=EoHSProfiler(log_dir='logs/eohs', log_style='complex', run_mode=run_mode,
                                        using_algo_designed_path=using_algo_designed_path),
                  evaluation=task,
                  max_sample_nums=50,
                  max_generations=None,
                  pop_size=10,
                  num_samplers=4,
                  num_evaluators=4,
                  debug_mode=False)

    method.run(mode=run_mode)


if __name__ == '__main__':
    main()
