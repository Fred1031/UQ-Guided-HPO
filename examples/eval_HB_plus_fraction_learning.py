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

dataset = 'cifar100'  # options: 'cifar10-valid', 'cifar100', 'ImageNet16-120'

# Load test data
def load_test_data(test_id = 0, dataset = 'ImageNet16-120'):
	rank2index = prepare_dataset(test_id, dataset = dataset)

	return rank2index


from HB_plus_learning import hyperband_plus

from skopt.space import Integer


def test_HB_plus(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, rank2index = rank2index, dataset = dataset, is_tss=True) / 100, integer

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
	hyperparameters = results[0][1]['integer']

	logging.info('scores: {}'.format(scores))
	logging.info('hyperparameters: {}'.format(hyperparameters))

	return scores, hyperparameters


def test(rank2index):


	ratio_list_SD = [0.01, 0.03, 0.1, 0.3, 1]

	result = []
	for ratio in ratio_list_SD:
		logging.info('current ratio: {}'.format(ratio))

		scores, hyperparameters = test_HB_plus(rank2index, budget_ratio=ratio)

		result.append(hyperparameters)
		logging.info('result for this ratio : {}'.format(str(result)))

	return


def main():

	logging.info('Starting...')

	rank2index = []
	test_id = 1

	tmp = []
	for test_id in range(32):

		logging.info('test id : {}'.format(test_id))

		rank2index = load_test_data(test_id, dataset=dataset)
		test(rank2index)
		continue


if __name__ == '__main__':
    main()
