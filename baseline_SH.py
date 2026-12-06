"""Successive Halving (SH) baseline.

Based on the Hyperband implementation for scikit-optimize at https://gist.github.com/Deepblue129/2c5fae9daf0529ed589018c6353c9f7b.
"""

import math
import logging
import random

from tqdm import tqdm

logger = logging.getLogger(__name__)


def _random_points(dimensions, n_points, random_seed=None, test=False):
	""" Generate a random sample of points from dimensions """
	# NOTE: We supply as `randint` to `random_state`; otherwise, dimensions with the same distribution would
	# receive the same sequence of random numbers.
	# We seed `random` so the random seeds generated are deterministic.
	random.seed(random_seed)
	points = {
		d.name: d.rvs(n_samples=n_points, random_state=random.randint(0, 2**32))
		for d in dimensions
	}
	if test == True:
		points = [{k: i for k in points} for i in range(n_points) if i != 47 and i >= 10 or i == 4 or i == 5 or i == 6]
	else:
		points = [{k: points[k][i] for k in points} for i in range(n_points)]

	return points


def successive_halving(
		objective,
		dimensions,
		max_resources_per_model=81,
		downsample=3,
		initial_resources=3,
		n_models=45,
		random_seed=None,
		progress_bar=True):
	"""
	Adaptation of the Successive Halving algorithm.

	tl;dr keep the best models every iteration of the `initial_models` downsampling each time

	Adaptation: Instead of running for N / 2 models for 2T, we run N / 2 models for T**downsample.
	This adaptation is the same adaptation of Successive Halving in hyperband.

	Reference: http://proceedings.mlr.press/v51/jamieson16.pdf
	Reference: http://www.argmin.net/2016/06/23/hyperband/

	Args:
		objective (callable): objective function to minimize
			Named Args:
				resources (int): number of resources (e.g. epochs) to use while training model
				checkpoint (any): saved data from past run
				**hyperparameters (any): hyperparameters to run
			Returns:
				score (float): score to minimize
				checkpoint (any): saved data from run
		dimensions (list of skopt.Dimensions): list of dimensions to minimize under
		max_resources_per_model: Max number of resources (e.g. epochs) to use per model
		downsample: Downsampling of models (e.g. halving is a downsampling of 2)
		initial_resources: Number of resources (e.g. epochs) to use initially to evaluate first
		  round.
		n_models (int): Number of models to evaluate
		random_seed (int, optional): Random seed for generating hyperparameters
		progress_bar (boolean or tqdm): Iff to use or update a progress bar.
	Returns:
		scores (list of floats): Scores of the top objective executions
		hyperparameters (list of lists of dict): Hyperparameters with a one to one correspondence
			to scores.
	"""
	if downsample <= 1:
		raise ValueError('Downsample must be > 1; otherwise, the number of resources allocated' +
						 'does not grow')

	round_n_models = lambda n: max(round(n), 1)

	total_resources_per_model = 0
	hyperparameters = _random_points(dimensions, round_n_models(n_models), random_seed, test=True)
	checkpoints = [None for _ in range(round_n_models(n_models))]
	scores = [math.inf for _ in range(round_n_models(n_models))]


	# Create a new progress bar
	remember_to_close = False
	if not isinstance(progress_bar, tqdm) and progress_bar:
		remember_to_close = True
		progress_bar = tqdm()
		# Keep tabs on a set of stats
		setattr(progress_bar, 'stats', {'min_score': math.inf, 'models_evaluated': 0})

	while total_resources_per_model < max_resources_per_model:
		# Compute number of resources to continue running each model with
		if total_resources_per_model == 0:
			update_n_resources = initial_resources
		else:
			update_n_resources = min(
				total_resources_per_model * downsample - total_resources_per_model,
				max_resources_per_model - total_resources_per_model)

		results = []

		cnt = 0
		for score, checkpoint, params in zip(scores, checkpoints, hyperparameters):
			new_score, new_checkpoint = objective(
				resources=update_n_resources, checkpoint=checkpoint, **params)
			new_score = min(score, new_score)
			results.append(tuple([new_score, new_checkpoint]))
			if isinstance(progress_bar, tqdm):
				progress_bar.update(update_n_resources)
				if progress_bar.stats['min_score'] < new_score:
					progress_bar.stats['min_score'] = new_score
					progress_bar.set_postfix(progress_bar.stats)
			cnt += 1


		total_resources_per_model += update_n_resources

		# NOTE: If this is not the last
		is_last_iteration = total_resources_per_model >= max_resources_per_model
		if not is_last_iteration:
			# Sort by score `k[0][0]`
			results = sorted(zip(results, hyperparameters), key=lambda k: -k[0][0])
			models_evaluated = len(results) - round_n_models(n_models / downsample)
			results = results[:round_n_models(n_models / downsample)]
			# Update `hyperparameters` lists
			results, hyperparameters = zip(*results)
			n_models = n_models / downsample
		else:
			models_evaluated = len(results)

		# Update `scores` and `checkpoints` lists
		scores, checkpoints = zip(*results)

		if isinstance(progress_bar, tqdm):
			progress_bar.stats['models_evaluated'] += models_evaluated
			progress_bar.set_postfix(progress_bar.stats)

	if remember_to_close:
		progress_bar.close()

	return scores, hyperparameters
