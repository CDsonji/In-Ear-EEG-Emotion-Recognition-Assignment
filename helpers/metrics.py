import numpy as np
def calculate_metrics(y_true, y_pred):
    # Confusion matrix components
    tp = np.sum((y_true == 1) & (y_pred == 1))  # Benign correctly classified
    tn = np.sum((y_true == 0) & (y_pred == 0))  # Malignant correctly classified
    fp = np.sum((y_true == 0) & (y_pred == 1))  # Malignant misclassified as Benign
    fn = np.sum((y_true == 1) & (y_pred == 0))  # Benign misclassified as Malignant

    cm = np.array([[tn, fp],
                   [fn, tp]])
    
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return accuracy, f1, cm

def print_metrics(accuracy, f1, cm):
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
