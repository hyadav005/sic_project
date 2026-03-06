"""
Sarcasm Detector: Flask API for real-time sarcasm detection.
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pickle
from pathlib import Path
import sys
import os

# Add src to path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from preprocessing.cleaning import clean_text
from preprocessing.tokenization import tokenize_text

app = Flask(__name__)
CORS(app)

# Load the best model and vectorizer
MODEL_DIR = Path('src/models')
BEST_MODEL_PATH = MODEL_DIR / 'logistic_regression.pkl'
VECTORIZER_PATH = MODEL_DIR / 'vectorizer.pkl'

def load_resources():
    if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None
    
    with open(BEST_MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
        
    return model, vectorizer

model, vectorizer = load_resources()

@app.route('/')
def index():
    return send_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({'error': 'Models not trained yet. Please run src/main.py first.'}), 500
    
    data = request.json
    headline = data.get('headline', '')
    
    if not headline:
        return jsonify({'error': 'No headline provided'}), 400
    
    # Preprocess
    cleaned = clean_text(headline)
    tokens = tokenize_text(cleaned)
    text_processed = ' '.join(tokens)
    
    # Vectorize
    vector = vectorizer.transform([text_processed])
    
    # Predict
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    
    # Calculate word importance for Explainable AI (XAI)
    # Get feature names from vectorizer
    feature_names = vectorizer.get_feature_names_out()
    # Get importance coefficients from the model
    # Note: model.model is the underlying sklearn LogisticRegression object
    coefficients = model.model.coef_[0]
    
    # Map words in input to their coefficients
    keyword_insights = []
    # Identify which tokens were in our original cleaned text
    input_tokens = set(tokens)
    
    # Find active features in this headline
    # Transform back to get feature indices
    # We can iterate through the input_tokens and find their matches in feature_names
    # Or just use the vector's indices
    feature_indices = vector.nonzero()[1]
    
    for idx in feature_indices:
        word = feature_names[idx]
        score = float(coefficients[idx])
        keyword_insights.append({
            'word': word,
            'importance': score,
            'type': 'sarcastic' if score > 0 else 'genuine'
        })
        
    # Sort by absolute importance
    keyword_insights = sorted(keyword_insights, key=lambda x: abs(x['importance']), reverse=True)
    
    # Sarcasm is class 1
    sarcasm_prob = float(probabilities[1])
    
    return jsonify({
        'headline': headline,
        'is_sarcasm': bool(prediction == 1),
        'confidence': sarcasm_prob if prediction == 1 else 1 - sarcasm_prob,
        'probability_sarcastic': sarcasm_prob,
        'insights': keyword_insights[:5] # Return top 5 most important words
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ready' if model else 'not_ready'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
