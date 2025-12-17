import pickle

training_dataset_path_list = ['data_cvrp_10_150_256_withbaseline.pkl',
                              'baseline_results_pyvrp.pkl'
                              ]

loaded_datasets = []
for dataset in training_dataset_path_list:
    loaded_dataset_one = pickle.load(open(dataset, 'rb'))
    loaded_datasets.extend(loaded_dataset_one)
    print(f"load dataset from {dataset}")

instance_set = {
    info_id: info
    for info_id, info in enumerate(loaded_datasets)
}

instance_id_set = tuple(instance_set.keys())