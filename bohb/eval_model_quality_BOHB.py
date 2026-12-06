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

# Load test data
def load_test_data(test_id = 0):
	rank2index = prepare_dataset(test_id)

	return rank2index


from bohb import BOHB
import configspace as cs


def test_BOHB(rank2index, budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, is_tss=True) / 100, integer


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


def main():

	logging.info('Starting...')

	rank2index = []
	test_id = 1

	tmp = []
	for test_id in range(10, 100):

		logging.info('test id : {}'.format(test_id))

		rank2index = load_test_data(test_id)
		result = test_BOHB(rank2index)

		tmp.append(result)
		logging.info('current results : {}'.format(tmp))

	for i in tmp:
		if i < 10:
			pass
		else:
			pass

	for i in tmp:
		if i < 10:
			logging.info(i-3)
		else:
			logging.info(i-6)


if __name__ == '__main__':
    main()
