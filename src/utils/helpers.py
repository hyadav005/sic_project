"""Helper functions for the sarcasm detection project."""

import json
import pickle
from pathlib import Path


def load_data(data_path='src/data/raw'):
    """
    Load training and testing data from files.
    
    Args:
        data_path (str): Path to data directory
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test)
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split
    
    # Load data from CSV file
    data_file = Path(data_path) / 'sarcasm_data.csv'
    
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found at {data_file}")
    
    df = pd.read_csv(data_file)
    
    # Extract features and labels
    X = df['headline'].tolist()
    y = df['is_sarcasm'].tolist()
    
    # Split data into training and testing sets (80-20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, y_train, X_test, y_test


def save_model(model, model_name):
    """
    Save trained model to disk.
    
    Args:
        model: Trained model to save
        model_name (str): Name of the model
    """
    model_path = Path('src/models') / f'{model_name}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {model_path}")


def load_model(model_name):
    """
    Load trained model from disk.
    
    Args:
        model_name (str): Name of the model
        
    Returns:
        Loaded model object
    """
    model_path = Path('src/models') / f'{model_name}.pkl'
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model


def save_results(results):
    """
    Save detailed results to JSON file.
    
    Args:
        results (dict): Results dictionary with detailed metrics
    """
    results_path = Path('results.json')
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = {}
    for model_name, metrics in results.items():
        serializable_results[model_name] = {
            'accuracy': float(metrics.get('accuracy', 0)),
            'precision': float(metrics.get('precision', 0)),
            'recall': float(metrics.get('recall', 0)),
            'f1_score': float(metrics.get('f1', 0)),
            'confusion_matrix': metrics.get('confusion_matrix', [])
        }
    
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    print(f"     ✓ Results saved: results.json")


def load_results(results_file='results.json'):
    """
    Load results from JSON file.
    
    Args:
        results_file (str): Path to results file
        
    Returns:
        dict: Results dictionary
    """
    with open(results_file, 'r') as f:
        results = json.load(f)
    return results
