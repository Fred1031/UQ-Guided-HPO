"""Experiment driver script (see README.md for the mapping to the paper's figures and tables)."""

import os
import sys
import time
import logging
import argparse

sys.path.append("../")
import utils

parser = argparse.ArgumentParser("Evaluating a model")
parser.add_argument('--checkpoint_path', type=str, default='../EXP-Learning', help='checkpoint and logging directory')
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


from baseline_SH import successive_halving
from learning_curve import successive_discarding

from skopt.space import Integer

# Evaluation
def test_SH(rank2index = [i for i in range(50)]):
	def objective(resources, rank2index = rank2index,  integer=0, checkpoint=None):
		return get_accuracy(integer, resources, is_tss=True, rank2index=rank2index), integer

	synthesized_dimensions = [Integer(0, 4, name='integer')]

	scores, hyperparameters = successive_halving(
			objective=objective,
			dimensions=synthesized_dimensions,
			max_resources_per_model=80,
			downsample=2,
			initial_resources=5,
			n_models=50,
			random_seed=None,
			progress_bar=True)

	return scores, hyperparameters

def test_SD(rank2index = [i for i in range(50)], budget_ratio=1.0):
	def objective(resources, rank2index = rank2index, integer=0, checkpoint=None):
		return get_accuracy(integer, resources, is_tss=True, rank2index=rank2index) / 100, integer

	synthesized_dimensions = [Integer(0, 4, name='integer')]

	scores, hyperparameters = successive_discarding(
			objective = objective,
			dimensions = synthesized_dimensions,
			max_resources_per_round = 250,
			total_budgets = 250*5 * budget_ratio,
			threshold = 0.95,   # Hyperparameter: threshold
			initial_resources=3,
			n_models = 50,
			random_seed=None,
			progress_bar=True,
			test=True)

	return scores, hyperparameters


def test(rank2index):


	scores_SH, hyperparameters_SH = test_SH(rank2index)

	scores_SD, hyperparameters_SD = test_SD(rank2index)
	logging.info('Successive Halving : {}{}'.format(str(scores_SH), str(hyperparameters_SH)))
	logging.info('Successive Discarding : {}{}'.format(scores_SD, hyperparameters_SD))


	return scores_SD[0], hyperparameters_SD[0]['integer']

def main():

	logging.info('Starting...')

	rank2index = []
	test_id = 1

	tmp = []
	for test_id in range(3):

		logging.info('test id : {}'.format(test_id))

		rank2index = load_test_data(test_id)
		scores, hyperparameters = test(rank2index)  # Select an approach to test
		tmp.append(hyperparameters)

		logging.info('current results : {}'.format(tmp))


if __name__ == '__main__':
    main()
