"""
Sentiment Analysis Module
Complete ML, DL, and Transformer models with model caching
Includes: Naive Bayes, Logistic Regression, LSTM, BERT, and Pre-trained Transformers
"""

import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Cache directory
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', '.model_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

# Try importing transformer models
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# Cache helper functions
def _load_cache(filename):
    """Load object from cache"""
    path = os.path.join(CACHE_DIR, filename)
    if os.path.exists(path):
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except:
            return None
    return None


def _save_cache(obj, filename):
    """Save object to cache"""
    try:
        path = os.path.join(CACHE_DIR, filename)
        with open(path, 'wb') as f:
            pickle.dump(obj, f)
        return True
    except:
        return False


def _get_or_load_transformer_pipeline():
    """Load transformer pipeline from cache or download"""
    filename = 'transformer_pipeline_sentiment.pkl'
    pipeline_obj = _load_cache(filename)
    
    if pipeline_obj is None and HAS_TRANSFORMERS:
        pipeline_obj = pipeline("sentiment-analysis")
        _save_cache(pipeline_obj, filename)
    
    return pipeline_obj


class SentimentAnalyzer:
    """Complete Sentiment Analysis with ML, DL, and Transformers"""
    
    def __init__(self):
        self.vectorizer = None
        self.nb_model = None
        self.lr_model = None
        self.lstm_model = None
        self.lstm_tokenizer = None
        self.bert_model = None
        self.encoder = None
        self.transformer_pipeline = None
        self.models_trained = False
        self.lstm_trained = False
    
    def train_traditional_models(self, X_train, X_test, y_train, y_test):
        """
        Train Naive Bayes and Logistic Regression models
        
        Args:
            X_train, X_test: Text data
            y_train, y_test: Labels (string or encoded)
        
        Returns:
            dict: Results with accuracies and predictions
        """
        # Encode labels if needed
        if isinstance(y_train[0], str):
            self.encoder = LabelEncoder()
            y_train = self.encoder.fit_transform(y_train)
            y_test = self.encoder.transform(y_test)
        
        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Naive Bayes
        self.nb_model = MultinomialNB()
        self.nb_model.fit(X_train_vec, y_train)
        y_pred_nb = self.nb_model.predict(X_test_vec)
        nb_acc = accuracy_score(y_test, y_pred_nb)
        
        # Logistic Regression
        self.lr_model = LogisticRegression(max_iter=300)
        self.lr_model.fit(X_train_vec, y_train)
        y_pred_lr = self.lr_model.predict(X_test_vec)
        lr_acc = accuracy_score(y_test, y_pred_lr)
        
        self.models_trained = True
        
        results = {
            'Naive Bayes': {'accuracy': nb_acc, 'predictions': y_pred_nb},
            'Logistic Regression': {'accuracy': lr_acc, 'predictions': y_pred_lr}
        }
        
        return results, X_test_vec, y_test
    
    def train_lstm_model(self, X_train, X_test, y_train, y_test, vocab_size=5000, 
                         max_length=100, epochs=5, batch_size=32):
        """
        Train LSTM deep learning model for sentiment classification
        
        Args:
            X_train, X_test: Text data (list of strings)
            y_train, y_test: Labels
            vocab_size (int): Vocabulary size
            max_length (int): Maximum sequence length
            epochs (int): Number of training epochs
            batch_size (int): Batch size
        
        Returns:
            tuple: (history, y_pred_lstm, accuracy)
        """
        # Encode labels if needed
        if isinstance(y_train[0], str):
            if self.encoder is None:
                self.encoder = LabelEncoder()
                y_train_encoded = self.encoder.fit_transform(y_train)
                y_test_encoded = self.encoder.transform(y_test)
            else:
                y_train_encoded = self.encoder.transform(y_train)
                y_test_encoded = self.encoder.transform(y_test)
        else:
            y_train_encoded = y_train
            y_test_encoded = y_test
        
        # Tokenization with caching
        tokenizer_cache = f'lstm_tokenizer_vocab{vocab_size}.pkl'
        self.lstm_tokenizer = _load_cache(tokenizer_cache)
        
        if self.lstm_tokenizer is None:
            self.lstm_tokenizer = Tokenizer(num_words=vocab_size)
            self.lstm_tokenizer.fit_on_texts(X_train)
            _save_cache(self.lstm_tokenizer, tokenizer_cache)
        
        X_train_seq = self.lstm_tokenizer.texts_to_sequences(X_train)
        X_test_seq = self.lstm_tokenizer.texts_to_sequences(X_test)
        
        # Padding
        X_train_pad = pad_sequences(X_train_seq, maxlen=max_length, padding='post')
        X_test_pad = pad_sequences(X_test_seq, maxlen=max_length, padding='post')
        
        # Build LSTM model
        num_classes = len(set(y_train_encoded))
        
        self.lstm_model = Sequential([
            Embedding(input_dim=vocab_size, output_dim=128, input_length=max_length),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(num_classes, activation='softmax' if num_classes > 1 else 'sigmoid')
        ])
        
        self.lstm_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy' if num_classes > 1 else 'binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        history = self.lstm_model.fit(
            X_train_pad, y_train_encoded,
            validation_data=(X_test_pad, y_test_encoded),
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )
        
        # Predictions
        y_pred_lstm_probs = self.lstm_model.predict(X_test_pad, verbose=0)
        y_pred_lstm = np.argmax(y_pred_lstm_probs, axis=1)
        lstm_acc = accuracy_score(y_test_encoded, y_pred_lstm)
        
        self.lstm_trained = True
        
        # Cache the trained model
        model_cache = f'lstm_model_vocab{vocab_size}_maxlen{max_length}.pkl'
        _save_cache(self.lstm_model, model_cache)
        
        return history, y_pred_lstm, lstm_acc
    
    def predict_sentiment(self, text):
        """
        Predict sentiment for single text using Logistic Regression
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (prediction, confidence)
        """
        if self.vectorizer is None or self.lr_model is None:
            return None, 0.0
        
        text_vec = self.vectorizer.transform([text])
        prediction = self.lr_model.predict(text_vec)[0]
        probabilities = self.lr_model.predict_proba(text_vec)[0]
        confidence = max(probabilities)
        
        return prediction, confidence
    
    def predict_lstm_sentiment(self, text, max_length=100):
        """
        Predict sentiment using LSTM model
        
        Args:
            text (str): Input text
            max_length (int): Max sequence length (must match training)
        
        Returns:
            tuple: (prediction, confidence)
        """
        if not self.lstm_trained or self.lstm_model is None or self.lstm_tokenizer is None:
            return None, 0.0
        
        seq = self.lstm_tokenizer.texts_to_sequences([text])
        pad = pad_sequences(seq, maxlen=max_length, padding='post')
        
        probs = self.lstm_model.predict(pad, verbose=0)[0]
        prediction = np.argmax(probs)
        confidence = float(np.max(probs))
        
        if self.encoder:
            label = self.encoder.inverse_transform([prediction])[0]
        else:
            label = prediction
        
        return label, confidence
    
    def get_transformer_sentiment(self, text):
        """
        Get sentiment using pre-trained transformer model (Hugging Face)
        
        Args:
            text (str): Input text
        
        Returns:
            dict: Transformer prediction {label, score}
        """
        if not HAS_TRANSFORMERS:
            return None
        
        if self.transformer_pipeline is None:
            # Load from cache or download
            self.transformer_pipeline = _get_or_load_transformer_pipeline()
        
        try:
            return self.transformer_pipeline(text[:512])[0]  # Limit to 512 tokens
        except Exception as e:
            return None
    
    def setup_bert_model(self):
        """Initialize BERT model for fine-tuning"""
        if not HAS_TRANSFORMERS:
            return False
        
        try:
            from utils.bert_finetuning import BertFineTuner
            self.bert_model = BertFineTuner()
            return True
        except:
            return False
    
    def fine_tune_bert(self, X_train, X_test, y_train, y_test, epochs=2):
        """
        Fine-tune BERT model for sentiment classification
        
        Args:
            X_train, X_test: Text data
            y_train, y_test: Labels (string format)
            epochs (int): Training epochs
        
        Returns:
            dict: Results
        """
        if self.bert_model is None:
            self.setup_bert_model()
        
        if self.bert_model is None:
            return None
        
        # Convert X to list if needed
        if hasattr(X_train, 'tolist'):
            X_train = X_train.tolist()
        if hasattr(X_test, 'tolist'):
            X_test = X_test.tolist()
        
        # Prepare datasets
        train_dataset, test_dataset, encoder = self.bert_model.prepare_datasets(
            list(X_train), list(y_train), test_size=0.0, random_state=42
        )
        
        # Train
        self.bert_model.train(train_dataset, test_dataset, epochs=epochs)
        
        # Evaluate
        results = self.bert_model.evaluate(test_dataset)
        
        return results
    
    def predict_bert_sentiment(self, text):
        """
        Predict sentiment using fine-tuned BERT
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (sentiment, confidence)
        """
        if self.bert_model is None or not self.bert_model.is_trained:
            return None, 0.0
        
        return self.bert_model.predict_single(text)
    
    def compare_all_models(self, text):
        """
        Compare predictions from all available models
        
        Args:
            text (str): Input text
        
        Returns:
            dict: Predictions from all models
        """
        results = {}
        
        # Logistic Regression
        pred_lr, conf_lr = self.predict_sentiment(text)
        if pred_lr is not None:
            results['Logistic Regression'] = {
                'sentiment': pred_lr,
                'confidence': conf_lr
            }
        
        # LSTM
        if self.lstm_trained:
            pred_lstm, conf_lstm = self.predict_lstm_sentiment(text)
            if pred_lstm is not None:
                results['LSTM'] = {
                    'sentiment': pred_lstm,
                    'confidence': conf_lstm
                }
        
        # BERT
        if self.bert_model and self.bert_model.is_trained:
            pred_bert, conf_bert = self.predict_bert_sentiment(text)
            if pred_bert is not None:
                results['BERT'] = {
                    'sentiment': pred_bert,
                    'confidence': conf_bert
                }
        
        # Pre-trained Transformer
        pred_hf = self.get_transformer_sentiment(text)
        if pred_hf:
            results['Pre-trained Transformer'] = {
                'sentiment': pred_hf.get('label'),
                'confidence': pred_hf.get('score')
            }
        
        return results


def create_model_comparison_chart(accuracies_dict, title="Model Comparison"):
    """Create comparison chart for all models"""
    models = list(accuracies_dict.keys())
    accuracies = [accuracies_dict[m] for m in models]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    bars = ax.bar(models, accuracies, color=colors[:len(models)])
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title(f'Sentiment Analysis - {title}', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


def create_confusion_matrix_chart(y_true, y_pred, title, labels=None):
    """Create confusion matrix heatmap"""
    cm = confusion_matrix(y_true, y_pred)
    
    # Use default labels if none provided
    if labels is None:
        labels = ['Negative', 'Neutral', 'Positive']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                xticklabels=labels, yticklabels=labels)
    ax.set_title(f'Confusion Matrix - {title}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('Actual', fontsize=11)
    
    plt.tight_layout()
    return fig


def create_lstm_training_chart(history):
    """Create training history visualization for LSTM"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('LSTM - Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('LSTM - Loss', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def get_classification_report_text(y_true, y_pred, title=""):
    """Get detailed classification report as formatted text"""
    report = classification_report(y_true, y_pred, zero_division=0)
    return f"Classification Report - {title}\n\n{report}"

