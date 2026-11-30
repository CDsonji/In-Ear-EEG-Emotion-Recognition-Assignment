import numpy as np

class NearestMeanClassifierFromScratch:
    def __init__(self):
        self.classes = None
        self.centroids = {}

    def fit(self, X, y):
        """
        Calculates and stores the mean vector (centroid) for each class.
        """
        X = np.array(X)
        y = np.array(y)
        self.classes = np.unique(y)
        
        for c in self.classes:
            # Extract all training samples belonging to class c
            X_c = X[y == c]
            
            # Compute the mean vector (centroid) across features (axis=0)
            self.centroids[c] = np.mean(X_c, axis=0)

    def _predict_single(self, x):
        """Calculates distance from a single test sample to all centroids and picks the closest."""
        distances = {}
        
        for c in self.classes:
            centroid = self.centroids[c]
            # Compute Euclidean distance between test point and class centroid
            dist = np.sqrt(np.sum((x - centroid) ** 2))
            distances[c] = dist
            
        # Return the class label with the minimum distance
        return min(distances, key=distances.get)

    def predict(self, X_test):
        """Predicts class labels for a batch of test samples."""
        X_test = np.array(X_test)
        return np.array([self._predict_single(x) for x in X_test])