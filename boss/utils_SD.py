from scipy.stats import norm
from scipy.stats import expon
import numpy as np


def Phi(x, mean = 0, sd = 1):
	return norm(loc = mean, scale = sd).cdf(x)


# The probability that X1 > X2
def get_pair_wise_confidence(mu_1, sigma_1, mu_2, sigma_2, threshold = 0.85):
	probability = 0.0


	probability = Phi((mu_1 - mu_2) / np.sqrt(sigma_1 * sigma_1 + sigma_2 * sigma_2))

	return probability


# Use linear regression to predict the converged accuracy
# Input: e, the metric (accuracy) history
from sklearn.linear_model import LinearRegression

def get_learning_curve_mean_and_sigma(e):
    # Learning curve mean
    length = len(e)

    model = LinearRegression()

    x = np.array([i + 1 for i in range(length)]).reshape(-1, 1)
    e = -1 * np.array(e) # make the accuracy positive
    model.fit(x, e)

    accuracy_pred = model.predict(np.array(180).reshape(-1, 1))

    preds = model.predict(x)
    sigma = np.var(np.abs(e - preds))

    return min(0.9, accuracy_pred[0]), sigma

# The probability that Pred(X1) > Pred(X2)
# e: history of negative accuracy
def get_pair_wise_confidence_learning(e_1, sigma_1_underlying, e_2, sigma_2_underlying, threshold = 0.85):
	probability = 0.0


	mu_1, sigma_1_momentum = get_learning_curve_mean_and_sigma(e_1)
	mu_2, sigma_2_momentum = get_learning_curve_mean_and_sigma(e_2)


	# both accuracies are above 90%
	if mu_1 >= 0.9 - 1e-3 and mu_2 >= 0.9 - 1e-3:
		return 1.0

	return get_pair_wise_confidence(mu_1, sigma_1_underlying + sigma_1_momentum, mu_2, sigma_2_underlying + sigma_2_momentum, threshold)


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
