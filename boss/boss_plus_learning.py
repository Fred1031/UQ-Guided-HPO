# Derived from bohb-hpo (https://github.com/goktug97/bohb-hpo), MIT License; see third_party/bohb-hpo/LICENSE.
import copy

import numpy as np
import scipy

import configspace as cs

from utils_SD import get_sigma
from utils_SD import get_pair_wise_confidence
from utils_SD import get_pair_wise_confidence_learning


class Log():
	def __init__(self, size):
		self.size = size
		self.logs = np.empty(self.size, dtype=dict)
		self.best = {'loss': np.inf}

	def __getitem__(self, index):
		return self.logs[index]

	def __setitem__(self, index, value):
		self.logs[index] = value

	def __repr__(self):
		string = []
		string.append(f's_max: {self.size}')
		for s, log in enumerate(self.logs):
			string.append(f's: {s}')
			for budget in log:
				string.append(f'Budget: {budget}')
				string.append(f'Loss: {log[budget]["loss"]}')
				string.append(str(log[budget]['hyperparameter']))
		string.append('Best Hyperparameter Configuration:')
		string.append(f'Budget: {self.best["budget"]}')
		string.append(f'Loss: {self.best["loss"]}')
		string.append(str(self.best['hyperparameter']))
		return '\n'.join(string)


class BOHB:
	def __init__(self, configspace, evaluate, max_budget, min_budget,
				 eta=3, best_percent=0.15, random_percent=1/3, n_samples=64,
				 bw_factor=3, min_bandwidth=1e-3, n_proc=1):
		self.eta = eta
		self.configspace = configspace
		self.max_budget = max_budget
		self.min_budget = min_budget
		self.evaluate = evaluate

		self.best_percent = best_percent
		self.random_percent = random_percent
		self.n_samples = n_samples
		self.min_bandwidth = min_bandwidth
		self.bw_factor = bw_factor
		self.n_proc = n_proc

		self.s_max = int(np.log(self.max_budget/self.min_budget) / np.log(self.eta))
		self.budget = (self.s_max + 1) * self.max_budget

		self.kde_good = None
		self.kde_bad = None
		self.samples = np.array([])

	def optimize(self, threshold_ss = 0.5):
		logs = Log(self.s_max+1)
		total_budget_used = 0
		for s in reversed(range(self.s_max + 1)):
			logs[s] = {}
			n = int(np.ceil(
				(self.budget * (self.eta ** s)) / (self.max_budget * (s + 1))))

			if n >= 50:
				n = 50

			r = self.max_budget * (self.eta ** -s)
			r = self.max_budget * (self.eta ** -s) # for sub-sampling instead of boss
			self.kde_good = None
			self.kde_bad = None
			self.samples = np.array([])

			total_resources_per_model = 0

			boss_losses = [[] for i in range(n)]
			boss_epochs = [0 for i in range(n)]

			# sample a configuration

			sample_test = self.get_sample()


			# sub sampling arrange
			id2order = [0] * 50
			order2id = []
			counter = 0
			for j in range(n):
				if j < 10 and (j != 4 and j !=5 and j!=6):
					continue
				id2order[j] = counter
				order2id.append(j)
				counter += 1
				b = int(r * self.eta)
				for plus in range(b):
					boss_losses[j].append(self.evaluate({'integer' : j}, plus + 1))

				boss_epochs[j] = b


			for i in range(1, s+1):
				n_i = n * self.eta ** (-i)  # Number of configs
				r_i = r * self.eta ** (i)  # Budget

				total_resources_per_model = r_i

				logs[s][r_i] = {'loss': np.inf}

				samples = []
				losses = []

				idxc = np.argmax(boss_epochs)

				most_epochs = boss_epochs[int(idxc)]
				preference_set = []
				for j in range(n):
					this_epochs = boss_epochs[j]
					if this_epochs == 0 :
						continue

					if this_epochs < np.sqrt(np.log(most_epochs)):
						preference_set.append(j)
						continue

					# pairwise confidence check filter
					round_number = i
					if round_number == 1 or round_number >= 4 or True:
						pairwise_confidence = get_pair_wise_confidence(boss_losses[idxc][boss_epochs[idxc] - 1], get_sigma(boss_epochs[idxc]), boss_losses[j][boss_epochs[j] - 1], get_sigma(boss_epochs[j]))
					else:
						pairwise_confidence = get_pair_wise_confidence_learning(boss_losses[idxc], get_sigma(boss_epochs[idxc]), boss_losses[j], get_sigma(boss_epochs[j]))
					if pairwise_confidence < threshold_ss:
						continue

					this_average = np.mean(boss_losses[j])

					if this_epochs >= most_epochs:
						continue

					flag = False
					for k in range(most_epochs - this_epochs + 1):
						if this_average < np.mean(boss_losses[idxc][k : k + this_epochs]):
							flag = True
							break

					if flag == True:
						preference_set.append(j)


				if len(preference_set) == 0:
					for plus in range(int(r_i)):
						boss_losses[idxc].append(self.evaluate({'integer' : idxc}, boss_epochs[idxc] + plus + 1))
					boss_epochs[idxc] += int(r_i)
				else:
					for idx in preference_set:
						for plus in range(int(r_i / len(preference_set))):
							boss_losses[idx].append(self.evaluate({'integer' : idx}, boss_epochs[idx] + plus + 1))
						boss_epochs[idx] += int(r_i / len(preference_set))

				for j in range(n):
					if j < 10 and (j !=4 and j !=5 and j !=6):
						continue
					losses.append(boss_losses[j][boss_epochs[j] - 1])


				midx = np.argmin(losses)
				logs[s][r_i]['loss'] = losses[midx]
				logs[s][r_i]['hyperparameter'] = {'Integer' : midx}

				if logs[s][r_i]['loss'] < logs.best['loss']:
					logs.best['loss'] = logs[s][r_i]['loss']
					logs.best['budget'] = r_i
					logs.best['hyperparameter'] = logs[s][r_i]['hyperparameter']


				n = n

			break # for sub-sampling instead of boss


		return logs.best['hyperparameter'], total_budget_used

	def get_sample(self):
		if self.kde_good is None or np.random.random() < self.random_percent:
			if len(self.samples):
				idx = np.random.randint(0, len(self.samples))
				sample = self.samples[idx]
				self.samples = np.delete(self.samples, idx)
				return sample
			else:
				return self.configspace.sample_configuration()

		# Sample from the good data
		best_tpe_val = np.inf
		for _ in range(self.n_samples):
			idx = np.random.randint(0, len(self.kde_good.configurations))
			configuration = copy.deepcopy(self.kde_good.configurations[idx])
			for hyperparameter, bw in zip(configuration, self.kde_good.bw):
				if hyperparameter.type == cs.Type.Continuous:
					value = hyperparameter.value
					bw = bw * self.bw_factor
					hyperparameter.value = scipy.stats.truncnorm.rvs(
						-value/bw, (1-value)/bw, loc=value, scale=bw)
				elif hyperparameter.type == cs.Type.Discrete:
					if np.random.rand() >= (1-bw):
						idx = np.random.randint(len(hyperparameter.choices))
						hyperparameter.value = idx
				else:
					raise NotImplementedError

			tpe_val = (self.kde_bad.pdf(configuration.to_list()) /
					   self.kde_good.pdf(configuration.to_list()))
			if tpe_val < best_tpe_val:
				best_tpe_val = tpe_val
				best_configuration = configuration

		return best_configuration
