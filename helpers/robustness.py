import numpy as np

def evaluate_model_robustness(model_class, X_train_full, y_train_full, X_test, y_test, model_name="Model", model_kwargs=None):
    """
    Evaluates a classifier's robustness against Gaussian noise added to the test set.
    
    Parameters:
    -----------
    model_class : class
        The uninstantiated classifier class (e.g., KNNFromScratch or GaussianNaiveBayesFromScratch).
    X_train_full : ndarray
        Full training feature matrix.
    y_train_full : ndarray
        Full training labels.
    X_test : ndarray
        Test feature matrix.
    y_test : ndarray
        Test labels.
    model_name : str, default="Model"
        Name of the model for display in the table header.
    model_kwargs : dict, default=None
        Keyword arguments to pass when initializing the model class.
        
    Returns:
    --------
    results : dict
        A dictionary containing accuracy and F1-scores for clean, small noise, and large noise scenarios.
    """
    if model_kwargs is None:
        model_kwargs = {}
        
    np.random.seed(42)
    
    # 1. Full training set standardization (preventing data leakage)
    mean = np.mean(X_train_full, axis=0)
    std = np.std(X_train_full, axis=0)
    std[std == 0] = 1e-8

    X_train_scaled = (X_train_full - mean) / std
    X_test_scaled = (X_test - mean) / std

    # Internal metrics helper function
    def compute_metrics(y_true, y_pred):
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        acc = (tp + tn) / len(y_true)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return acc, f1

    # Initialize and train the model
    model = model_class(**model_kwargs)
    model.fit(X_train_scaled, y_train_full)

    # 1. Clean Baseline Evaluation
    y_pred_clean = model.predict(X_test_scaled)
    acc_clean, f1_clean = compute_metrics(y_test, y_pred_clean)

    # 2. Small Gaussian Noise (5% of standard deviation in normalized space)
    noise_small = np.random.normal(0, 0.05, size=X_test_scaled.shape)
    X_test_small_noise = X_test_scaled + noise_small
    y_pred_small = model.predict(X_test_small_noise)
    acc_small, f1_small = compute_metrics(y_test, y_pred_small)

    # 3. Large Gaussian Noise (20% of standard deviation in normalized space)
    noise_large = np.random.normal(0, 0.20, size=X_test_scaled.shape)
    X_test_large_noise = X_test_scaled + noise_large
    y_pred_large = model.predict(X_test_large_noise)
    acc_large, f1_large = compute_metrics(y_test, y_pred_large)

    # Display Formatted Summary Table
    print("\n" + "="*65)
    print(f" Robustness Evaluation: {model_name}")
    print("="*65)
    print(f"{'Noise Scenario':<22} | {'Accuracy (%)':<12} | {'F1-Score':<10}")
    print("-" * 65)
    print(f"{'Clean (No Noise)':<22} | {acc_clean*100:<12.2f} | {f1_clean:<10.4f}")
    print(f"{'Small Noise (5%)':<22} | {acc_small*100:<12.2f} | {f1_small:<10.4f}")
    print(f"{'Large Noise (20%)':<22} | {acc_large*100:<12.2f} | {f1_large:<10.4f}")
    print("="*65)

    return {
        'clean': (acc_clean, f1_clean),
        'small_noise': (acc_small, f1_small),
        'large_noise': (acc_large, f1_large)
    }