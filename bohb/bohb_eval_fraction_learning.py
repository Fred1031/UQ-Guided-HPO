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

dataset = 'ImageNet16-120'  # options: 'cifar10-valid', 'cifar100', 'ImageNet16-120'

# Load test data
def load_test_data(test_id = 0, dataset = 'ImageNet16-120'):
	rank2index = prepare_dataset(test_id, dataset = dataset)

	return rank2index


from bohb_learning import BOHB
import configspace as cs


def test_BOHB(rank2index, budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, rank2index = rank2index, dataset = dataset, is_tss=True) / 100, integer


	def evaluate(params, n_iterations):
		loss = 0.0
		if n_iterations >= 200:
			n_iterations = 199

		loss = -objective(**params, resources=n_iterations)[0]
		return loss

	integer = cs.CategoricalHyperparameter('integer', [i for i in range(50) if i >= 10 or i == 4 or i ==5 or i ==6])
	configspace = cs.ConfigurationSpace([integer])

	opt = BOHB(configspace, evaluate, max_budget=1250 * budget_ratio * 0.05, min_budget=1)


	logs = opt.optimize()

	best_config = logs[0].best['hyperparameter'][0].value

	return best_config


def test(rank2index):

	ratio_list_SD = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.3, 0.32999999999999996, 0.36, 0.39, 0.42, 0.44999999999999996, 0.48, 0.51, 0.54, 0.57, 0.6, 0.63, 0.6599999999999999, 0.69, 0.72, 0.75, 0.78, 0.8099999999999999, 0.84, 0.87, 0.8999999999999999, 0.9299999999999999, 0.96, 1.0]

	result = []
	for ratio in ratio_list_SD:
		logging.info('current ratio: {}'.format(ratio))

		hyperparameters = test_BOHB(rank2index, budget_ratio=ratio)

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
