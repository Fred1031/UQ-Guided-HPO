"""Experiment driver script (see README.md for the mapping to the paper's figures and tables)."""

import os
import sys
import time
import logging
import argparse

sys.path.append("../")
import utils

parser = argparse.ArgumentParser("Evaluating a model")
parser.add_argument('--checkpoint_path', type=str, default='../EXP', help='checkpoint and logging directory')
parser.add_argument('--model_name', type=str, default='SuccessiveDiscarding', help='name of model')
args = parser.parse_args()

# Logging settings
utils.create_exp_dir(args.checkpoint_path)
args.checkpoint_path = '{}/{}-{}'.format(args.checkpoint_path, args.model_name, time.strftime("%Y%m%d-%H%M%S"))
utils.create_exp_dir(args.checkpoint_path)
log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
	format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler(os.path.join(args.checkpoint_path, 'log.txt'))
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)


from data.nasbench2.nats import prepare_dataset
from data.nasbench2.nats import get_accuracy

dataset = 'cifar10-valid'  # options: 'cifar10-valid', 'cifar100', 'ImageNet16-120'

# Load test data
def load_test_data(test_id = 0, dataset = 'ImageNet16-120'):
	rank2index = prepare_dataset(test_id, dataset = dataset)

	return rank2index


from baseline_HB import hyperband
from hpo import hyperband_plus

from skopt.space import Integer


def test_HB(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, rank2index = rank2index, dataset = dataset, is_tss=True) / 100, integer

	synthesized_dimensions = [Integer(0, 49, name='integer')]

	scores, hyperparameters = hyperband(
			objective = objective,
			dimensions = synthesized_dimensions,
			max_resources_per_model = 80,
			total_resources = 250*5 * budget_ratio,
			random_seed=None,
			progress_bar=True)


	results = sorted(zip(scores, hyperparameters), key = lambda k: -k[0])

	scores = results[0][0]
	hyperparameters = results

	logging.info('scores: {}'.format(scores))
	logging.info('hyperparameters: {}'.format(hyperparameters))

	return scores, hyperparameters

def test_HB_plus(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, is_tss=True, rank2index=rank2index) / 100, integer

	synthesized_dimensions = [Integer(0, 49, name='integer')]

	scores, hyperparameters = hyperband_plus(
			objective = objective,
			dimensions = synthesized_dimensions,
			max_resources_per_model = 80,
			total_resources = 250*5 * budget_ratio,
			random_seed=None,
			progress_bar=True)


	results = sorted(zip(scores, hyperparameters), key = lambda k: -k[0])

	scores = results[0][0]
	hyperparameters = results

	logging.info('scores: {}'.format(scores))
	logging.info('hyperparameters: {}'.format(hyperparameters))

	return scores, hyperparameters


def get_result(hyperparameters):
	results = []

	for result in hyperparameters:
		results.append(result[1]['integer'])

	return results

def check_superior(results, A_results):
	length = min(len(results), len(A_results))

	for i in range(length):
		if results[i] < A_results[i]:
			return True
		elif results[i] > A_results[i]:
			return False

	return False


def test(rank2index):
	scores_SH, hyperparameters_SH = test_HB(rank2index)

	results_SH = get_result(hyperparameters_SH)


	ratio_list = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
	budget_ratio = 1.0
	budget_result = []
	scores_result = []

	for ratio in ratio_list:
		scores_SD, hyperparameters_SD = test_HB_plus(rank2index, budget_ratio=ratio)
		results_SD = get_result(hyperparameters_SD)

		# Compare the results of SH and SD
		if check_superior(results_SH, results_SD) == True:
			break

		budget_ratio = ratio
		budget_result = results_SD
		scores_result = scores_SD

	logging.info('Successive Halving : {}{}'.format(str(scores_SH), str(hyperparameters_SH)))
	logging.info('Successive Discarding : {}{}'.format(scores_result, budget_result))
	logging.info('budget ratio: {}'.format(budget_ratio))

	return budget_ratio


def main():

	logging.info('Starting...')

	rank2index = []
	test_id = 1

	budget_ratio_list = []

	for test_id in range(10, 32):

		logging.info('test id : {}'.format(test_id))

		rank2index = load_test_data(test_id, dataset=dataset)

		budget_ratio = test(rank2index)

		budget_ratio_list.append(budget_ratio)
		logging.info('Budget ratio result : {}'.format(budget_ratio_list))


if __name__ == '__main__':
    main()
