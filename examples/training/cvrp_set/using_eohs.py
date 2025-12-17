import sys

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.cvrp_construct_set import CVRPSEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.eohs import EoHS,EoHSProfiler


def main():
    run_mode = 'Using'  # Training, Using, Combined
    using_algo_designed_path = r"C:\0_QL_work\015_DyEvo\EohS\EoH-S\examples\training\cvrp_set\logs\eohs\20251216_111117_Problem_EoH"

    task = CVRPSEvaluation(
        timeout_seconds=120,
        run_mode=run_mode,
        training_datasets=[
            'cvrp_clustered_cap30-60_n30-60_num20_train.pkl',
            'cvrp_clustered_cap30-60_n80-120_num20_train.pkl',
            'cvrp_clustered_cap30-60_n180-200_num20_train.pkl',
            'cvrp_clustered_cap90-110_n80-120_num20_train.pkl',
            'cvrp_heavy_cap30-60_n30-60_num20_train.pkl',
            'cvrp_heavy_cap30-60_n80-120_num20_train.pkl',
            'cvrp_heavy_cap30-60_n180-200_num20_train.pkl',
            'cvrp_heavy_cap90-110_n80-120_num20_train.pkl',
            'cvrp_uniform_cap30-60_n30-60_num20_train.pkl',
            'cvrp_uniform_cap30-60_n80-120_num20_train.pkl',
            'cvrp_uniform_cap30-60_n180-200_num20_train.pkl',
            'cvrp_uniform_cap90-110_n80-120_num20_train.pkl',
        ],
        testing_datasets=[
            'cvrp_clustered_cap30-60_n30-60_num10_test.pkl',
            'cvrp_clustered_cap30-60_n80-120_num10_test.pkl',
            'cvrp_clustered_cap30-60_n180-200_num10_test.pkl',
            'cvrp_clustered_cap90-110_n80-120_num10_test.pkl',
            'cvrp_heavy_cap30-60_n30-60_num10_test.pkl',
            'cvrp_heavy_cap30-60_n80-120_num10_test.pkl',
            'cvrp_heavy_cap30-60_n180-200_num10_test.pkl',
            'cvrp_heavy_cap90-110_n80-120_num10_test.pkl',
            'cvrp_uniform_cap30-60_n30-60_num10_test.pkl',
            'cvrp_uniform_cap30-60_n80-120_num10_test.pkl',
            'cvrp_uniform_cap30-60_n180-200_num10_test.pkl',
            'cvrp_uniform_cap90-110_n80-120_num10_test.pkl',
        ],
        whocall='eohs'
    )

    llm = HttpsApi(host='api.bltcy.ai',  # your host endpoint, e.g., api.openai.com/v1/completions, api.deepseek.com
                   key='sk-0hCjhh3wBUP7H2TQF9B6D290Ee604cAc88633dDc5f68B0Ed',  # your key, e.g., sk-abcdefghijklmn
                   model='gpt-4o-mini',  # your llm, e.g., gpt-3.5-turbo, deepseek-chat
                   timeout=60)

    method = EoHS(llm=llm,
                 profiler=EoHSProfiler(log_dir='logs/eohs', log_style='simple', run_mode=run_mode,
                                               using_algo_designed_path=using_algo_designed_path),
                 evaluation=task,
                 max_sample_nums=2000,
                 max_generations=None,
                 pop_size=10,
                 num_samplers=8,
                 num_evaluators=8,
                 local_algo_base='init_seed_for_all.json',
                 debug_mode=False)

    method.run(mode=run_mode)


if __name__ == '__main__':
    main()
