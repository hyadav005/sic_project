"""Tokenization module for breaking text into tokens."""

import re


def tokenize_text(text):
    """
    Tokenize text into words.
    
    Args:
        text (str): Cleaned text to tokenize
        
    Returns:
        list: List of tokens (words)
    """
    tokens = text.split()
    return tokens


def tokenize_sentences(text):
    """
    Tokenize text into sentences.
    
    Args:
        text (str): Raw text to tokenize
        
    Returns:
        list: List of sentences
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def tokenize_ngrams(tokens, n=2):
    """
    Create n-grams from tokens.
    
    Args:
        tokens (list): List of tokens
        n (int): Size of n-grams
        
    Returns:
        list: List of n-grams
    """
    ngrams = [' '.join(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    return ngrams
