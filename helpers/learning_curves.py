import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def evaluate_and_plot_learning_curve(model_class, X_train_full, y_train_full, X_test, y_test, model_name="Model", model_kwargs=None):
    """
    Evaluates a classifier across different training set fractions and plots its learning curve.
    
    Parameters:
    -----------
    model_class : class
        The uninstantiated classifier class (e.g., KNNFromScratch).
    X_train_full : ndarray
        Full training feature matrix.
    y_train_full : ndarray
        Full training labels.
    X_test : ndarray
        Test feature matrix.
    y_test : ndarray
        Test labels.
    model_name : str, default="Model"
        Name of the model for plot labels and prints.
    model_kwargs : dict, default=None
        Keyword arguments to pass when initializing the model class.
        
    Returns:
    --------
    accuracies : list
        Accuracy scores for each training fraction.
    f1_scores : list
        F1 scores for each training fraction.
    """
    if model_kwargs is None:
        model_kwargs = {}
        
    fractions = [0.20, 0.40, 0.60, 0.80, 1.00]
    accuracies = []
    f1_scores = []

    print(f"\n========================================")
    print(f" Evaluating Learning Curve: {model_name}")
    print(f"========================================")
    
    for frac in fractions:
        if frac < 1.0:
            X_tr, _, y_tr, _ = train_test_split(
                X_train_full, y_train_full, train_size=frac, random_state=42, stratify=y_train_full
            )
        else:
            X_tr, y_tr = X_train_full, y_train_full

        # Z-score standardization fitted strictly on the current reduced training slice
        mean = np.mean(X_tr, axis=0)
        std = np.std(X_tr, axis=0)
        std[std == 0] = 1e-8

        X_tr_scaled = (X_tr - mean) / std
        X_te_scaled = (X_test - mean) / std

        # Initialize, fit, and predict using the passed model class
        model = model_class(**model_kwargs)
        model.fit(X_tr_scaled, y_tr)
        y_pred = model.predict(X_te_scaled)

        # Calculate metrics internally
        tp = np.sum((y_test == 1) & (y_pred == 1))
        tn = np.sum((y_test == 0) & (y_pred == 0))
        fp = np.sum((y_test == 0) & (y_pred == 1))
        fn = np.sum((y_test == 1) & (y_pred == 0))

        acc = (tp + tn) / len(y_test)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        accuracies.append(acc)
        f1_scores.append(f1)
        
        print(f"Train Fraction: {int(frac*100):>3}% ({X_tr.shape[0]:>3} samples) | Accuracy: {acc*100:.2f}% | F1-Score: {f1:.4f}")

    # Plotting the Effect of Training Set Size
    plt.figure(figsize=(8, 5))
    plt.plot([f * 100 for f in fractions], accuracies, marker='o', label=f'{model_name} - Accuracy', color='blue')
    plt.plot([f * 100 for f in fractions], f1_scores, marker='s', label=f'{model_name} - F1-Score', color='green')
    plt.xlabel('Training Set Percentage (%)')
    plt.ylabel('Score')
    plt.title(f'Performance vs. Training Set Size: {model_name}')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(0.75, 1.02)
    plt.tight_layout()
    plt.legend()
    plt.show()
    plt.close() # Crucial to release the figure handle in external modules

    return accuracies, f1_scores