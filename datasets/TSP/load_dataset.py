import pickle

training_dataset_path_list = ['tsp_heterogeneous_size10-30_num10_test.pkl',
                              # 'tsp_heterogeneous_90-100_train.pkl'
                              ]

datasets = []
for dataset in training_dataset_path_list:
    dataset = pickle.load(open(dataset, 'rb'))
    datasets.extend(dataset)
    print(f"load dataset from {dataset}")

instance_set = {
    info_id: info
    for info_id, info in enumerate(datasets)
}

instance_id_set = tuple(instance_set.keys())