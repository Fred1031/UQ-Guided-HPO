from regression_result import get_more_info

def prepare_dataset(test_id = 0, is_tss = True, dataset = 'ImageNet16-120'):
	import random

	# randomly choose 20 distinct candidates out of 50
	random_list = random.sample(range(0, 50), 20)

	random_list = sorted(random_list)
	return random_list


rank2index_sample = [1, 42, 16, 6, 21, 33, 32, 8, 5, 7, 18, 36, 30, 14, 34, 13, 43, 26, 46, 35, 17, 49, 31, 47, 38, 23, 22, 27, 20, 37, 39, 45, 41, 11, 29, 19, 4, 48, 25, 3, 0, 9, 24, 28, 2, 44, 40, 15, 10, 12]
def get_accuracy(candidate_id, iepoch=199, rank2index = rank2index_sample, dataset='ImageNet16-120', is_tss=True, hp="200", verbose=False, mode="train-accuracy"):
	'''
		argument:
			candidate_id: the index of the queried configuration, 1 is best
		output:
			the accuracy of the particular epoch
	'''

	if is_tss:
		info = get_more_info(rank2index[candidate_id], dataset, iepoch, hp)
	else:
		hp = 90
		iepoch = 89
		info = get_more_info(candidate_id, dataset, iepoch, hp)

	return info['train-accuracy']
