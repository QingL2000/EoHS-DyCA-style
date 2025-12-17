import sys

sys.path.append('../../')  # This is for finding all the modules

from llm4ad.task.optimization.online_bin_packing_set import OBPSEvaluation
from llm4ad.tools.llm.llm_api_https import HttpsApi
from llm4ad.method.eohs import EoHS,EoHSProfiler


def main():
    run_mode = 'Training'  # Training, Using, Combined

    llm = HttpsApi(host='api.bltcy.ai',  # your host endpoint, e.g., api.openai.com/v1/completions, api.deepseek.com
                   key='sk-0hCjhh3wBUP7H2TQF9B6D290Ee604cAc88633dDc5f68B0Ed',  # your key, e.g., sk-abcdefghijklmn
                   model='gpt-4o-mini',  # your llm, e.g., gpt-3.5-turbo, deepseek-chat
                   timeout=60)


    task = OBPSEvaluation(
        timeout_seconds=120,
        run_mode=run_mode,
        training_datasets=['./obp_uniform_cap100_len200-500_num20_train.pkl',
                           './obp_weibull_cap100_len200-500_num20_train.pkl',
                           './obp_bimodal_cap100_len200-500_num20_train.pkl',
                           './obp_uniform_cap100_len800-1000_num20_train.pkl',
                           './obp_weibull_cap100_len800-1000_num20_train.pkl',
                           './obp_bimodal_cap100_len800-1000_num20_train.pkl',
                           './obp_uniform_cap100_len1200-1500_num20_train.pkl',
                           './obp_weibull_cap100_len1200-1500_num20_train.pkl',
                           './obp_bimodal_cap100_len1200-1500_num20_train.pkl',
                           './obp_uniform_cap100_len1700-2000_num20_train.pkl',
                           './obp_weibull_cap100_len1700-2000_num20_train.pkl',
                           './obp_bimodal_cap100_len1700-2000_num20_train.pkl'],

        testing_datasets=['./obp_uniform_cap100_len200-500_num10_test.pkl',
                          './obp_weibull_cap100_len200-500_num10_test.pkl',
                          './obp_bimodal_cap100_len200-500_num10_test.pkl',
                          './obp_uniform_cap100_len800-1000_num10_test.pkl',
                          './obp_weibull_cap100_len800-1000_num10_test.pkl',
                          './obp_bimodal_cap100_len800-1000_num10_test.pkl',
                          './obp_uniform_cap100_len1200-1500_num10_test.pkl',
                          './obp_weibull_cap100_len1200-1500_num10_test.pkl',
                          './obp_bimodal_cap100_len1200-1500_num10_test.pkl',
                          './obp_uniform_cap100_len1700-2000_num10_test.pkl',
                          './obp_weibull_cap100_len1700-2000_num10_test.pkl',
                          './obp_bimodal_cap100_len1700-2000_num10_test.pkl',
                          './obp_uniform_cap200_len200-2000_num10_test.pkl',
                          './obp_uniform_cap500_len200-2000_num10_test.pkl'],

        whocall='eohs')



    method = EoHS(llm=llm,
                 profiler=EoHSProfiler(log_dir='logs/eohs', log_style='simple'),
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
