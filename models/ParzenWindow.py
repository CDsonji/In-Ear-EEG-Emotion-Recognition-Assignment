import numpy as np

class ParzenWindowFromScratch:
    def __init__(self, h=1.0):
        """
        Parameters:
        -----------
        h : float, default=1.0
            Bandwidth parameter (window size) for the Gaussian kernel density estimator.
        """
        self.h = h
        self.classes = None
        self.X_train = None
        self.y_train = None
        self.priors = {}

    def fit(self, X, y):
        """
        Stores the training data and calculates class prior probabilities.
        """
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.classes = np.unique(y)
        n_samples = self.X_train.shape[0]

        # Calculate prior probabilities P(Y = c)
        for c in self.classes:
            self.priors[c] = np.sum(self.y_train == c) / n_samples

    def _predict_single(self, x):
        """Computes posterior probabilities for a single test sample x and returns the best class."""
        n_features = self.X_train.shape[1]
        posteriors = {}

        for c in self.classes:
            # Extract training samples belonging to class c
            X_c = self.X_train[self.y_train == c]
            N_c = X_c.shape[0]
            
            if N_c == 0:
                posteriors[c] = 0.0
                continue

            # 1. Compute squared Euclidean distances: ||x - x_i||^2
            dist_sq = np.sum((X_c - x) ** 2, axis=1)

            # 2. Compute Gaussian kernel values for all points in class c
            # Formula: phi(u) = (1 / (h * sqrt(2*pi))^d) * exp(- ||x - x_i||^2 / (2 * h^2))
            exponent = -dist_sq / (2 * (self.h ** 2))
            normalization_factor = 1.0 / ((self.h * np.sqrt(2 * np.pi)) ** n_features)
            kernel_values = normalization_factor * np.exp(exponent)
            
            # 3. Estimate class-conditional density: p_hat(x | y = c)
            class_likelihood = np.mean(kernel_values)
            
            # 4. Posterior is proportional to Likelihood * Prior
            posteriors[c] = class_likelihood * self.priors[c]

        # Return the class label with the highest posterior probability
        return max(posteriors, key=posteriors.get)

    def predict(self, X_test):
        """Predicts class labels for a batch of test samples."""
        X_test = np.array(X_test)
        return np.array([self._predict_single(x) for x in X_test])