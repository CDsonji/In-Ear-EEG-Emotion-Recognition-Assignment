import numpy as np
from collections import Counter

class KNNFromScratch:
    def __init__(self, k=5, weights='uniform', metric='euclidean', p=2):
        """
        Parameters:
        -----------
        k : int, default=5
            Number of nearest neighbors to use.
        weights : str, default='uniform'
            Weight function used in prediction:
            - 'uniform' : uniform weights (standard majority voting)
            - 'distance' : weight points by the inverse of their distance
        metric : str, default='euclidean'
            Distance metric to use ('euclidean', 'manhattan', or 'minkowski')
        p : int or float, default=2
            Power parameter for the Minkowski metric.
            p=1 corresponds to Manhattan distance.
            p=2 corresponds to Euclidean distance.
        """
        self.k = k
        self.weights = weights
        self.metric = metric
        self.p = p

    def fit(self, X, y):
        # Memory storage phase (Lazy learning)
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X_test):
        X_test = np.array(X_test)
        predictions = [self._predict_single(x) for x in X_test]
        return np.array(predictions)

    def _compute_distances(self, x_single):
        """Calculates distance between x_single and all stored training samples."""
        if self.metric == 'euclidean' or (self.metric == 'minkowski' and self.p == 2):
            # L2 norm
            return np.sqrt(np.sum((self.X_train - x_single) ** 2, axis=1))
        
        elif self.metric == 'manhattan' or (self.metric == 'minkowski' and self.p == 1):
            # L1 norm
            return np.sum(np.abs(self.X_train - x_single), axis=1)
        
        elif self.metric == 'minkowski':
            # Lp norm
            return np.sum(np.abs(self.X_train - x_single) ** self.p, axis=1) ** (1.0 / self.p)
        
        else:
            raise ValueError(f"Unsupported metric or norm configuration: metric={self.metric}, p={self.p}")

    def _predict_single(self, x_single):
        # 1. Compute distances using configured metric/norm
        distances = self._compute_distances(x_single)
        
        # 2. Get indices of the k smallest distances
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = self.y_train[k_indices]
        k_nearest_distances = distances[k_indices]

        # 3. Handle Voting Mechanism
        if self.weights == 'uniform':
            # Standard Majority Voting
            most_common = Counter(k_nearest_labels).most_common(1)
            return most_common[0][0]

        elif self.weights == 'distance':
            # Weighted Voting by Inverse Distance: w_i = 1 / d_i
            # Adding a small epsilon (1e-5) to avoid division by zero if distance is 0
            weights = 1.0 / (k_nearest_distances + 1e-5)
            
            # Aggregate weights per class
            class_weights = {}
            for label, weight in zip(k_nearest_labels, weights):
                class_weights[label] = class_weights.get(label, 0.0) + weight
                
            # Return class label with maximum weight sum
            return max(class_weights, key=class_weights.get)
        
        else:
            raise ValueError(f"Unsupported weight type: {self.weights}")