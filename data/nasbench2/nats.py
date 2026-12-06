from nats_bench import create


rank2index_sample = [1, 42, 16, 6, 21, 33, 32, 8, 5, 7, 18, 36, 30, 14, 34, 13, 43, 26, 46, 35, 17, 49, 31, 47, 38, 23, 22, 27, 20, 37, 39, 45, 41, 11, 29, 19, 4, 48, 25, 3, 0, 9, 24, 28, 2, 44, 40, 15, 10, 12]

def get_accuracy(candidate_id, iepoch=199, rank2index = rank2index_sample, dataset='ImageNet16-120', is_tss=True, hp="200", verbose=False, mode="train-accuracy"):
	'''
		argument:
			candidate_id: the index of the queried configuration, 1 is best
		output:
			the accuracy of the particular epoch
	'''

	if is_tss:
		api = create(None, 'tss', fast_mode=True, verbose=False)
		info = api.get_more_info(rank2index[candidate_id], dataset, iepoch, hp)
	else:
		api = create(None, 'sss', fast_mode=True, verbose=False)
		hp = 90
		iepoch = 89
		info = api.get_more_info(candidate_id, dataset, iepoch, hp)

	return info[mode]


def get_accuracy_2_prepare_dataset(candidate_id, iepoch=199, dataset='ImageNet16-120', is_tss=True, hp="200", verbose=False, mode="test-accuracy"):
	'''
		argument:
			candidate_id: the index of the queried configuration, 1 is best
		output:
			the accuracy of the particular epoch
	'''

	if is_tss:
		api = create(None, 'tss', fast_mode=True, verbose=False)
		info = api.get_more_info(candidate_id, dataset, iepoch, hp)
	else:
		api = create(None, 'sss', fast_mode=True, verbose=False)
		hp = 90
		iepoch = 89
		info = api.get_more_info(candidate_id, dataset, iepoch, hp)

	return info[mode]


def prepare_dataset(test_id = 0, is_tss = True, dataset = 'ImageNet16-120'):
	'''
		is_tss: whether to use the NATS-Bench topology search space
	'''
	index2rank = {}
	rank2index = []
	accuracy_list = []
	index_list = [i for i in range(test_id * 50, (test_id + 1) * 50)]
	for index in index_list:
		accuracy_list.append(get_accuracy_2_prepare_dataset(index, is_tss=is_tss, mode='train-accuracy'))

	results = sorted(zip(accuracy_list, index_list), key=lambda k: -k[0])

	rank = 0
	result_list = []
	for result in results:
		rank += 1
		index2rank[result[1]] = rank
		rank2index.append(result[1])

		result_list.append(get_accuracy_2_prepare_dataset(result[1], mode='test-accuracy', dataset=dataset))

	print('train-accuracy : ', results)
	print('test-accuracy : ', result_list)
	return rank2index

