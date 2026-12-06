from scipy.stats import norm
from scipy.stats import expon
import numpy as np


def Phi(x, mean = 0, sd = 1):
	return norm(loc = mean, scale = sd).cdf(x)

def phi(x, mean = 0, sd = 1):
	return norm(loc = mean, scale = sd).pdf(x)

def get_topk_confidence(mu_array, m, sigma, threshold=0.85):

	n = len(mu_array)
	probability = 0.0


	total_iteration = round(1.0 / sigma)
	if sigma < 0.05:
		total_iteration *= 2
	y = 1.0 / total_iteration
	delta_y = 1.0 / total_iteration

	total_pdf = 0

	for iteration in range(total_iteration):

		part_1 = 0.0
		part_2 = 1.0

		y += delta_y

		for i in range(m):
			phi_x = phi(y, mu_array[i], sigma)
			Phi_x = Phi(y, mu_array[i], sigma)
			if Phi_x > 1e-120:
				part_1 += phi_x / Phi_x
			part_2 *= Phi_x

		total_pdf += part_1 * part_2 * delta_y

		for i in range(m, n):
			part_2 *= Phi(y, mu_array[i], sigma)

		probability += part_1 * part_2 * delta_y


	return probability


def get_next_round_n_model(mu_array, sigma, model_sigma, threshold, n_models=5):
    n_configurations = len(mu_array)
    n_configurations = min(n_configurations, n_models)

    n_models = n_configurations
    ans = 1
    l = 1
    r = n_models

    while (l <= r):
        mid = (l + r) // 2
        probability = get_topk_confidence(mu_array, mid, sigma, model_sigma)

        if probability > threshold:
            ans = mid
            r = mid - 1
        else:
            l = mid + 1

    return ans


def get_new_sigma(total_resources_per_model):
	'''
	Add segment-based approximation
	'''
	x = total_resources_per_model
	if x <= 5:
		return 0.035
	if x < 50:
		return expon.pdf((x - 5)/45) / 27
	else:
		return 0.0023 + 0.000033 * (x - 50)

def get_sigma(total_resources_per_model):
	return get_new_sigma(total_resources_per_model)


from sklearn.linear_model import LinearRegression

def get_learning_curve_mean_and_sigma(e):
    # Learning curve mean
    length = len(e)

    model = LinearRegression()

    x = np.array([i + 1 for i in range(length)]).reshape(-1, 1)
    e = np.array(e)
    model.fit(x, e)

    accuracy_pred = model.predict(np.array(180).reshape(-1, 1))

    preds = model.predict(x)
    sigma = np.var(np.abs(e - preds))

    return min(0.9, accuracy_pred[0]), sigma
