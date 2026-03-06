"""Vectorization module for converting text to numerical vectors."""

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


def vectorize_text(X_train, X_test, method='tfidf'):
    """
    Convert text to numerical vectors.
    
    Args:
        X_train (list): Training text data
        X_test (list): Testing text data
        method (str): Vectorization method ('tfidf' or 'count')
        
    Returns:
        tuple: Vectorized training and testing data
    """
    # Convert token lists back to strings for vectorizer
    X_train_text = [' '.join(tokens) for tokens in X_train]
    X_test_text = [' '.join(tokens) for tokens in X_test]
    
    if method == 'tfidf':
        vectorizer = TfidfVectorizer(max_features=5000)
    else:
        vectorizer = CountVectorizer(max_features=5000)
    
    X_train_vectors = vectorizer.fit_transform(X_train_text)
    X_test_vectors = vectorizer.transform(X_test_text)
    
    return X_train_vectors, X_test_vectors, vectorizer
