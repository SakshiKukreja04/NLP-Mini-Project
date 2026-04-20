"""
BERT Fine-tuning for Sentiment Analysis
Complete implementation with pickle-based model caching
"""

import os
import pickle
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Cache directory
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', '.model_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

try:
    from datasets import Dataset
    from transformers import (
        BertTokenizer,
        BertForSequenceClassification,
        TrainingArguments,
        Trainer,
        pipeline as hf_pipeline
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# Caching Functions
def _get_cache_path(model_name, cache_type='tokenizer'):
    """Get cache file path for model/tokenizer"""
    safe_name = model_name.replace('/', '_')
    return os.path.join(CACHE_DIR, f'{safe_name}_{cache_type}.pkl')


def _load_from_cache(cache_path):
    """Load object from pickle cache"""
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except:
            return None
    return None


def _save_to_cache(obj, cache_path):
    """Save object to pickle cache"""
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(obj, f)
        return True
    except:
        return False


def _get_or_download_tokenizer(model_name):
    """Load tokenizer from cache or download"""
    cache_path = _get_cache_path(model_name, 'tokenizer')
    tokenizer = _load_from_cache(cache_path)
    
    if tokenizer is None and HAS_TRANSFORMERS:
        tokenizer = BertTokenizer.from_pretrained(model_name)
        _save_to_cache(tokenizer, cache_path)
    
    return tokenizer


def _get_or_download_model(model_name, num_labels):
    """Load model from cache or download"""
    cache_path = _get_cache_path(model_name, f'model_labels{num_labels}')
    model = _load_from_cache(cache_path)
    
    if model is None and HAS_TRANSFORMERS:
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
        _save_to_cache(model, cache_path)
    
    return model


class BertFineTuner:
    """Complete BERT Fine-tuning Pipeline with Model Caching"""
    
    def __init__(self, model_name='bert-base-uncased', num_labels=3):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.encoder = None
        self.is_trained = False
        self.results = None
        
        if HAS_TRANSFORMERS:
            # Load tokenizer from cache or download
            self.tokenizer = _get_or_download_tokenizer(model_name)
    
    def prepare_datasets(self, texts, labels, test_size=0.2, random_state=42):
        """Prepare datasets for BERT training
        
        Args:
            texts (list): List of text strings
            labels (list): List of label strings (e.g., 'positive', 'negative', 'neutral')
            test_size (float): Test split ratio
            random_state (int): Random seed
        
        Returns:
            tuple: (train_dataset, test_dataset, encoder)
        """
        if not HAS_TRANSFORMERS:
            return None, None, None
        
        # Encode labels
        self.encoder = LabelEncoder()
        encoded_labels = self.encoder.fit_transform(labels)
        
        # Split data
        from sklearn.model_selection import train_test_split
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, encoded_labels, test_size=test_size, random_state=random_state
        )
        
        # Create datasets
        train_dataset = Dataset.from_dict({
            "text": train_texts.tolist() if hasattr(train_texts, 'tolist') else list(train_texts),
            "label": train_labels.tolist() if hasattr(train_labels, 'tolist') else list(train_labels)
        })
        
        test_dataset = Dataset.from_dict({
            "text": test_texts.tolist() if hasattr(test_texts, 'tolist') else list(test_texts),
            "label": test_labels.tolist() if hasattr(test_labels, 'tolist') else list(test_labels)
        })
        
        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                padding='max_length',
                truncation=True,
                max_length=128
            )
        
        train_dataset = train_dataset.map(tokenize_function, batched=True)
        test_dataset = test_dataset.map(tokenize_function, batched=True)
        
        # Format for PyTorch
        train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
        test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
        
        return train_dataset, test_dataset, self.encoder
    
    def setup_model(self):
        """Initialize BERT model for sequence classification (with caching)"""
        if not HAS_TRANSFORMERS:
            return False
        
        # Load from cache or download
        self.model = _get_or_download_model(self.model_name, self.num_labels)
        return True
    
    def train(self, train_dataset, test_dataset, epochs=2, batch_size=8, 
              learning_rate=2e-5, output_dir='./bert_results'):
        """Train BERT model
        
        Args:
            train_dataset: Training dataset from prepare_datasets
            test_dataset: Test dataset from prepare_datasets
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            learning_rate (float): Learning rate
            output_dir (str): Output directory for results
        
        Returns:
            dict: Training results
        """
        if not HAS_TRANSFORMERS:
            return None
        
        if self.model is None:
            self.setup_model()
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            eval_strategy="epoch",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=0.01,
            logging_dir='./bert_logs',
            logging_steps=10,
            save_strategy="epoch",
            load_best_model_at_end=True,
            report_to="none"  # Disable wandb
        )
        
        # Compute metrics function
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = logits.argmax(axis=1)
            return {"accuracy": accuracy_score(labels, predictions)}
        
        # Trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics
        )
        
        # Train
        print("Starting BERT fine-tuning...")
        self.trainer.train()
        
        self.is_trained = True
        return True
    
    def evaluate(self, test_dataset):
        """Evaluate trained model
        
        Args:
            test_dataset: Test dataset
        
        Returns:
            dict: Evaluation metrics
        """
        if not self.is_trained or self.trainer is None:
            return None
        
        results = self.trainer.evaluate()
        self.results = results
        return results
    
    def predict(self, texts):
        """Make predictions on new texts
        
        Args:
            texts (list): List of texts to predict
        
        Returns:
            tuple: (predictions array, probabilities array)
        """
        if not self.is_trained or self.model is None:
            return None, None
        
        predictions = self.trainer.predict(
            Dataset.from_dict({
                "text": texts if isinstance(texts, list) else [texts],
                "label": [0] * len(texts if isinstance(texts, list) else [texts])
            }).map(
                lambda examples: self.tokenizer(
                    examples['text'],
                    padding='max_length',
                    truncation=True,
                    max_length=128
                ),
                batched=True
            ).map(lambda x: {**x, 'label': x.get('label', 0)})
        )
        
        pred_array = predictions.predictions.argmax(axis=1)
        pred_probs = torch.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
        
        return pred_array, pred_probs
    
    def predict_single(self, text):
        """Predict sentiment for single text
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (label, confidence)
        """
        if not self.is_trained or self.encoder is None:
            return None, 0.0
        
        predictions, probs = self.predict([text])
        if predictions is None:
            return None, 0.0
        
        pred_label = self.encoder.inverse_transform([predictions[0]])[0]
        confidence = probs[0].max()
        
        return pred_label, float(confidence)
    
    def save_model(self, path='./saved_bert_model'):
        """Save trained model
        
        Args:
            path (str): Save directory
        """
        if self.model is None:
            return False
        
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        return True
    
    def load_model(self, path='./saved_bert_model'):
        """Load trained model
        
        Args:
            path (str): Model directory
        
        Returns:
            bool: Success status
        """
        if not HAS_TRANSFORMERS:
            return False
        
        try:
            self.tokenizer = BertTokenizer.from_pretrained(path)
            self.model = BertForSequenceClassification.from_pretrained(path)
            self.is_trained = True
            return True
        except:
            return False


class SentimentPipeline:
    """Complete sentiment analysis with multiple models"""
    
    def __init__(self):
        self.bert_tuner = None
        self.hf_pipeline = None
        self.models_trained = False
    
    def load_huggingface_pipeline(self):
        """Load pre-trained HF pipeline"""
        if not HAS_TRANSFORMERS:
            return False
        
        try:
            self.hf_pipeline = hf_pipeline("sentiment-analysis")
            return True
        except:
            return False
    
    def get_bert_sentiment(self, text):
        """Get sentiment using fine-tuned BERT
        
        Args:
            text (str): Input text
        
        Returns:
            tuple: (sentiment, confidence)
        """
        if self.bert_tuner is None or not self.bert_tuner.is_trained:
            return None, 0.0
        
        return self.bert_tuner.predict_single(text)
    
    def get_hf_sentiment(self, text):
        """Get sentiment using pre-trained HF model
        
        Args:
            text (str): Input text
        
        Returns:
            dict: HF model output
        """
        if self.hf_pipeline is None:
            if not self.load_huggingface_pipeline():
                return None
        
        try:
            result = self.hf_pipeline(text[:512])[0]  # Limit to 512 tokens
            return result
        except:
            return None
    
    def compare_models(self, text):
        """Compare predictions from different models
        
        Args:
            text (str): Input text
        
        Returns:
            dict: Predictions from all models
        """
        results = {}
        
        # Fine-tuned BERT
        bert_pred, bert_conf = self.get_bert_sentiment(text)
        if bert_pred:
            results['fine_tuned_bert'] = {
                'sentiment': bert_pred,
                'confidence': bert_conf
            }
        
        # Pre-trained HF model
        hf_result = self.get_hf_sentiment(text)
        if hf_result:
            results['pre_trained_hf'] = hf_result
        
        return results


# Utility functions for dashboard integration

def create_bert_comparison_chart(y_true, y_pred_bert, y_pred_other, model_names):
    """Create comparison chart including BERT
    
    Args:
        y_true: True labels
        y_pred_bert: BERT predictions
        y_pred_other: Other model predictions
        model_names: Names of models
    
    Returns:
        dict: Accuracies
    """
    import matplotlib.pyplot as plt
    
    accuracies = {
        'BERT': accuracy_score(y_true, y_pred_bert)
    }
    
    if y_pred_other is not None:
        for name, pred in zip(model_names, y_pred_other):
            accuracies[name] = accuracy_score(y_true, pred)
    
    return accuracies


def get_bert_classification_report(y_true, y_pred):
    """Get detailed classification report for BERT predictions
    
    Args:
        y_true: True labels
        y_pred: BERT predictions
    
    Returns:
        str: Classification report
    """
    return classification_report(y_true, y_pred)


def get_bert_confusion_matrix(y_true, y_pred):
    """Get confusion matrix for BERT predictions
    
    Args:
        y_true: True labels
        y_pred: BERT predictions
    
    Returns:
        array: Confusion matrix
    """
    return confusion_matrix(y_true, y_pred)
