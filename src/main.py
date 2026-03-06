import sys
import os
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score
# Add current directory and src directory to path for easier imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from preprocessing.cleaning import clean_text
from preprocessing.tokenization import tokenize_text
from preprocessing.vectorization import vectorize_text

# Conditional imports for models
models_found = {}
try:
    from models.logistic_regression import LogisticRegressionClassifier
    models_found['Logistic Regression'] = LogisticRegressionClassifier
except ImportError:
    print("Warning: Logistic Regression model file not found.")

try:
    from models.naive_bayes import NaiveBayesClassifier
    models_found['Naive Bayes'] = NaiveBayesClassifier
except ImportError:
    pass

try:
    from models.svm import SVMClassifier
    models_found['SVM'] = SVMClassifier
except ImportError:
    pass
from utils.helpers import load_data, save_results, save_model
# Optional visualization
try:
    from utils.visualization import plot_results, plot_confusion_matrix
    visualization_found = True
except ImportError:
    visualization_found = False


def print_detailed_metrics(y_true, y_pred, model_name):
    """Print detailed performance metrics for a model."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    accuracy = (y_true == y_pred).mean()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print(f"\n{'='*60}")
    print(f"DETAILED METRICS FOR {model_name.upper()}")
    print(f"{'='*60}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} (How many detected sarcasms are actually sarcasm)")
    print(f"Recall:    {recall:.4f} (How many actual sarcasms were detected)")
    print(f"F1-Score:  {f1:.4f} (Balance between precision and recall)")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Not Sarcastic', 'Sarcastic']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                  Predicted Not Sarcastic | Predicted Sarcastic")
    print(f"Actual Not Sarcastic:     {cm[0,0]:3d}              {cm[0,1]:3d}")
    print(f"Actual Sarcastic:         {cm[1,0]:3d}              {cm[1,1]:3d}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm.tolist()
    }


def main():
    """Main function to run sarcasm detection pipeline."""
    print("\n" + "="*60)
    print("SARCASM DETECTOR - News Headline Analysis")
    print("="*60)
    
    # Load data
    print("\n[1/6] Loading data...")
    X_train, y_train, X_test, y_test = load_data()
    y_test = np.array(y_test)  # Convert to numpy array for metrics
    print(f"     ✓ Training samples: {len(X_train)}")
    print(f"     ✓ Testing samples: {len(X_test)}")
    
    # Preprocessing
    print("\n[2/6] Preprocessing data (cleaning text)...")
    X_train_cleaned = [clean_text(text) for text in X_train]
    X_test_cleaned = [clean_text(text) for text in X_test]
    print(f"     ✓ Removed special characters, URLs, converted to lowercase")
    
    # Tokenization
    print("\n[3/6] Tokenizing text (breaking into words)...")
    X_train_tokens = [tokenize_text(text) for text in X_train_cleaned]
    X_test_tokens = [tokenize_text(text) for text in X_test_cleaned]
    print(f"     ✓ Sample tokens: {X_train_tokens[0][:10]}...")
    
    # Vectorization
    print("\n[4/6] Vectorizing text (converting to numbers)...")
    X_train_vectors, X_test_vectors, vectorizer = vectorize_text(X_train_tokens, X_test_tokens)
    print(f"     ✓ Features created: {X_train_vectors.shape[1]} dimensions")
    
    # Save vectorizer for future predictions
    import pickle
    with open('src/models/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("     ✓ Vectorizer saved to src/models/vectorizer.pkl")
    
    # Model training and evaluation
    print("\n[5/6] Training machine learning models...")
    
    if not models_found:
        print("Error: No valid models found in src/models/")
        return
        
    models = {name: cls() for name, cls in models_found.items()}
    
    results = {}
    detailed_results = {}
    
    for model_name, model in models.items():
        print(f"\n     Training {model_name}...")
        model.train(X_train_vectors, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_vectors)
        
        # Get detailed metrics
        metrics = print_detailed_metrics(y_test, y_pred, model_name)
        results[model_name] = metrics['accuracy']
        detailed_results[model_name] = metrics
        
        # Plot confusion matrix
        if visualization_found:
            plot_confusion_matrix(metrics['confusion_matrix'], model_name)
        
        # Save model
        save_model(model, model_name.lower().replace(' ', '_'))
    
    # Summary comparison
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    for model_name, accuracy in results.items():
        print(f"{model_name:25s}: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    best_model = max(results, key=results.get)
    print(f"\n🏆 Best Model: {best_model} with {results[best_model]:.4f} accuracy")
    
    # Visualization
    if visualization_found:
        print("\n[6/6] Generating visualizations...")
        plot_results(results, title='Sarcasm Detection Model Comparison')
    else:
        print("\n[6/6] Skipping visualizations (module not found)...")
    
    # Save results
    save_results(detailed_results)
    
    print("\n" + "="*60)
    print("✓ Sarcasm detection pipeline completed successfully!")
    print("="*60)
    print("\nGenerated files:")
    print("  • model_performance.png - Model accuracy comparison")
    print("  • confusion_matrix_*.png - Detailed confusion matrices")
    print("  • results.json - Complete results with metrics")
    print("\nModels saved:")
    for model_name in models.keys():
        print(f"  • {model_name.lower().replace(' ', '_')}.pkl")


if __name__ == '__main__':
    main()
