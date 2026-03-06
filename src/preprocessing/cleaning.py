"""Text cleaning module for preprocessing raw text data."""

import re
import string


def clean_text(text):
    """
    Clean raw text by removing special characters, extra spaces, and converting to lowercase.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def remove_stopwords(text, stopwords=None):
    """
    Remove common stopwords from text.
    
    Args:
        text (str): Cleaned text
        stopwords (list): List of stopwords to remove
        
    Returns:
        str: Text without stopwords
    """
    if stopwords is None:
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
    
    words = text.split()
    filtered_words = [word for word in words if word not in stopwords]
    return ' '.join(filtered_words)
