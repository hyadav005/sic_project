"""Logistic Regression classifier for sarcasm detection."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


class LogisticRegressionClassifier:
    """Logistic Regression classifier for text classification."""
    
    def __init__(self, max_iter=1000):
        """
        Initialize the Logistic Regression classifier.
        
        Args:
            max_iter (int): Maximum number of iterations
        """
        self.model = LogisticRegression(max_iter=max_iter, random_state=42)
        self.is_trained = False
    
    def train(self, X_train, y_train):
        """
        Train the Logistic Regression classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        self.model.fit(X_train, y_train)
        self.is_trained = True
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict on
            
        Returns:
            predictions: Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Features to predict on
            
        Returns:
            probabilities: Array of probabilities for each class
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            float: Accuracy score
        """
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        return accuracy
