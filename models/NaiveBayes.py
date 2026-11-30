import numpy as np

class GaussianNaiveBayesFromScratch:
    def __init__(self, var_smoothing=1e-9):
        """
        Parameters:
        -----------
        var_smoothing : float, default=1e-9
            Portion of the largest variance of all features that is added to 
            variances for calculation stability (prevents division by zero).
        """
        self.var_smoothing = var_smoothing
        self.classes = None
        self.mean = {}
        self.var = {}
        self.priors = {}

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.classes = np.unique(y)
        n_samples, n_features = X.shape

        for c in self.classes:
            X_c = X[y == c]
            # 1. Calculate prior probability P(Y = c)
            self.priors[c] = X_c.shape[0] / n_samples
            
            # 2. Calculate mean and variance for each feature given class c
            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0)
            
            # Add smoothing variance to prevent numerical issues (division by zero / zero variance)
            self.var[c] += self.var_smoothing * np.max(np.var(X, axis=0))

    def _calculate_gaussian_likelihood(self, class_idx, x):
        """Calculates log-likelihood of feature values x given a specific class using Gaussian PDF."""
        mean = self.mean[class_idx]
        var = self.var[class_idx]
        
        # Gaussian probability density function components
        numerator = np.exp(-((x - mean) ** 2) / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        
        # Compute probabilities, handling potential zeros safely
        probabilities = numerator / denominator
        return probabilities

    def _predict_single(self, x):
        posteriors = {}

        for c in self.classes:
            # Start with log prior: log(P(Y = c))
            prior = np.log(self.priors[c])
            
            # Compute likelihoods for all features using Gaussian distribution
            likelihoods = self._calculate_gaussian_likelihood(c, x)
            
            # Take log of likelihoods and sum them up (Naive assumption: conditional independence)
            # Adding a small epsilon prevents log(0)
            log_likelihood = np.sum(np.log(likelihoods + 1e-15))
            
            # Total posterior in log-space
            posteriors[c] = prior + log_likelihood

        # Return the class label with the highest posterior probability
        return max(posteriors, key=posteriors.get)

    def predict(self, X_test):
        X_test = np.array(X_test)
        return np.array([self._predict_single(x) for x in X_test])