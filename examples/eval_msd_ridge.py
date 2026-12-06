"""Experiment driver script (see README.md for the mapping to the paper's figures and tables)."""

import os
import sys
import time
import logging
import argparse

sys.path.append("../")
sys.path.append("../data")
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


from data.regression import prepare_dataset
from data.regression import get_accuracy

dataset = 'cifar10-valid'

# Load test data
def load_test_data(test_id = 0, dataset = 'ImageNet16-120'):
	rank2index = prepare_dataset(test_id, dataset = dataset)

	return rank2index


from baseline_SH import successive_halving
from hpo_msd_ridge import successive_discarding

from skopt.space import Integer

# Evaluation
def test_SH(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index,  integer=0, checkpoint=None):
		return -get_accuracy(integer, resources, rank2index = rank2index, dataset = dataset, is_tss=True), integer

	synthesized_dimensions = [Integer(0, 4, name='integer')]

	# configure budget ratio related hyperparameters
	total_budget = 500 * budget_ratio

	s_round = 5

	initial_resources = max(round(5 * budget_ratio), 1)
	max_resources_per_model = initial_resources * (16)


	scores, hyperparameters = successive_halving(
			objective=objective,
			dimensions=synthesized_dimensions,
			max_resources_per_model=max_resources_per_model,
			downsample=2,
			initial_resources=initial_resources,
			n_models=20,
			random_seed=None,
			progress_bar=True)

	return scores, hyperparameters

def test_SD(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return 1 - get_accuracy(integer, resources, rank2index = rank2index, dataset = dataset, is_tss=True) , integer

	synthesized_dimensions = [Integer(0, 4, name='integer')]

	scores, hyperparameters = successive_discarding(
			objective = objective,
			dimensions = synthesized_dimensions,
			max_resources_per_round = 100,
			total_budgets = 100*5 * budget_ratio,
			threshold = 0.9,
			initial_resources=3,
			n_models = 20,
			random_seed=None,
			progress_bar=True,
			test=True)

	return scores, hyperparameters

def get_result(hyperparameters):
	results = []

	for result in hyperparameters:
		results.append(result['integer'])

	return results


def test(rank2index):


	ratio_list = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
	ratio_list_SD = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.3, 0.33, 0.36, 0.39, 0.42, 0.45, 0.48, 0.51, 0.54, 0.57, 0.6, 0.63, 0.66, 0.69, 0.72, 0.75, 0.78, 0.81, 0.84, 0.87, 0.90, 0.93, 0.96, 1.0]
	budget_ratio = 1.0
	budget_result = []
	scores_result = []

	SH_return_result = []
	SD_return_result = []

	for ratio in ratio_list_SD:
		logging.info('current ratio: {}'.format(ratio))

		scores_SH, hyperparameters_SH = test_SH(rank2index, budget_ratio=ratio)
		results_SH = get_result(hyperparameters_SH)
		SH_return_result.append(results_SH[0])

		scores_SD, hyperparameters_SD = test_SD(rank2index, budget_ratio=ratio)
		results_SD = get_result(hyperparameters_SD)
		SD_return_result.append(results_SD[0])

		logging.info('Successive Halving : {}; Successive Discarding : {}'.format(str(SH_return_result), str(SD_return_result)))


def main():

	logging.info('Starting...')

	rank2index = []
	test_id = 1

	budget_ratio_list = []

	for test_id in range(32):

		logging.info('test id : {}'.format(test_id))

		rank2index = load_test_data(test_id, dataset=dataset)

		budget_ratio = test(rank2index)

		budget_ratio_list.append(budget_ratio)
		logging.info('Rank2index : {}'.format(rank2index))
		logging.info('Budget ratio result : {}'.format(budget_ratio_list))


if __name__ == '__main__':
    main()
