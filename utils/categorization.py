"""
Text Categorization Module
Handles rule-based and ML-based text categorization
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np
from collections import Counter

# Default categories and keywords
DEFAULT_CATEGORIES = {
    "Complaint": ["delay", "bad", "worst", "late", "cancel", "lost", "issue", "problem", "refund", "damaged"],
    "Praise": ["good", "great", "excellent", "love", "amazing", "awesome", "thanks", "wonderful"],
    "Suggestion": ["should", "improve", "suggest", "recommend", "better", "enhance"],
    "Query": ["how", "what", "why", "when", "where", "?", "help"],
    "Spam": ["buy", "offer", "free", "click", "subscribe", "limited"]
}


def categorize_text_rule_based(text, categories=None):
    """
    Rule-based text categorization using keyword matching
    
    Args:
        text (str): Input text
        categories (dict): Category keywords mapping
    
    Returns:
        str: Category
    """
    if categories is None:
        categories = DEFAULT_CATEGORIES
    
    text = text.lower()
    
    for category, keywords in categories.items():
        for word in keywords:
            if word in text:
                return category
    
    return "Other"


class TextCategorizer:
    """ML-based Text Categorization"""
    
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.categories = None
        self.is_trained = False
    
    def train(self, X_train, y_train, X_test=None, y_test=None):
        """
        Train categorization model
        
        Args:
            X_train: Training texts
            y_train: Training labels
            X_test: Test texts
            y_test: Test labels
        
        Returns:
            dict: Training results
        """
        # Vectorize texts
        self.vectorizer = TfidfVectorizer(max_features=5000)
        X_train_vec = self.vectorizer.fit_transform(X_train)
        
        # Train model
        self.model = LogisticRegression(max_iter=200)
        self.model.fit(X_train_vec, y_train)
        self.categories = list(set(y_train))
        self.is_trained = True
        
        results = {}
        
        # Training accuracy
        y_train_pred = self.model.predict(X_train_vec)
        results['train_accuracy'] = accuracy_score(y_train, y_train_pred)
        
        # Test accuracy if provided
        if X_test is not None and y_test is not None:
            X_test_vec = self.vectorizer.transform(X_test)
            y_test_pred = self.model.predict(X_test_vec)
            results['test_accuracy'] = accuracy_score(y_test, y_test_pred)
            results['test_predictions'] = y_test_pred
            results['classification_report'] = classification_report(y_test, y_test_pred)
        
        return results
    
    def predict(self, text):
        """
        Predict category for single text
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (prediction, confidence)
        """
        if not self.is_trained:
            return None, 0.0
        
        text_vec = self.vectorizer.transform([text])
        prediction = self.model.predict(text_vec)[0]
        probabilities = self.model.predict_proba(text_vec)[0]
        confidence = max(probabilities)
        
        return prediction, confidence
    
    def predict_batch(self, texts):
        """
        Predict categories for multiple texts
        
        Args:
            texts (list): List of texts
        
        Returns:
            list: Predictions
        """
        if not self.is_trained:
            return [None] * len(texts)
        
        text_vec = self.vectorizer.transform(texts)
        predictions = self.model.predict(text_vec)
        
        return predictions


def categorize_dataframe(df, text_column, method='rule-based', model=None):
    """
    Categorize all texts in a dataframe
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Column name with texts
        method (str): 'rule-based' or 'ml'
        model (TextCategorizer): Trained model for ML method
    
    Returns:
        pd.Series: Categories
    """
    if method == 'rule-based':
        return df[text_column].apply(categorize_text_rule_based)
    elif method == 'ml' and model is not None:
        return pd.Series(model.predict_batch(df[text_column].tolist()))
    else:
        return df[text_column].apply(categorize_text_rule_based)


def get_category_statistics(categories_series):
    """
    Get statistics about categories
    
    Args:
        categories_series (pd.Series): Series of categories
    
    Returns:
        dict: Category statistics
    """
    return categories_series.value_counts().to_dict()


def get_confusion_matrix(y_true, y_pred):
    """
    Get confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        tuple: (confusion_matrix_array, labels)
    """
    labels = sorted(list(set(y_true)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm, labels


def get_category_wordcloud(df, category_column, text_column, category):
    """
    Get top words for a specific category
    
    Args:
        df (pd.DataFrame): Input dataframe
        category_column (str): Category column name
        text_column (str): Text column name
        category (str): Target category
    
    Returns:
        dict: Word frequency for category
    """
    # Filter texts for this category
    category_texts = df[df[category_column] == category][text_column]
    
    # Combine all texts
    combined_text = ' '.join(category_texts.astype(str))
    
    # Split into words and count
    words = combined_text.lower().split()
    word_freq = Counter(words)
    
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'is', 'are', 'was', 'were', 'be', 'been', 'that', 'this', 'it', '@', 'with', 'from', 'by', 'as', 'of', 'not', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', ''}
    
    filtered_words = {word: freq for word, freq in word_freq.items() if word not in stop_words and len(word) > 2}
    
    return dict(sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:20])


def get_all_category_wordclouds(df, category_column, text_column):
    """
    Get word clouds for all categories
    
    Args:
        df (pd.DataFrame): Input dataframe
        category_column (str): Category column name
        text_column (str): Text column name
    
    Returns:
        dict: Word frequencies for each category
    """
    categories = df[category_column].unique()
    wordclouds = {}
    
    for category in categories:
        wordclouds[category] = get_category_wordcloud(df, category_column, text_column, category)
    
    return wordclouds
