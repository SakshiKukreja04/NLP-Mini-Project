"""
NLP Utils Package
Collection of modules for NLP pipeline
"""

from .preprocessing import clean_text, get_tokens, get_lemmas, get_ngrams, get_word_frequency
from .sentiment import SentimentAnalyzer, create_model_comparison_chart, create_confusion_matrix_chart
from .summarization import extractive_summarization, abstractive_summarization, get_dataset_insights, generate_dataset_summary
from .ner import extract_entities, extract_entities_batch, highlight_entities_html, get_entity_statistics
from .categorization import categorize_text_rule_based, TextCategorizer, categorize_dataframe, get_category_statistics

__all__ = [
    'clean_text',
    'get_tokens',
    'get_lemmas',
    'get_ngrams',
    'get_word_frequency',
    'SentimentAnalyzer',
    'create_model_comparison_chart',
    'create_confusion_matrix_chart',
    'extractive_summarization',
    'abstractive_summarization',
    'get_dataset_insights',
    'generate_dataset_summary',
    'extract_entities',
    'extract_entities_batch',
    'highlight_entities_html',
    'get_entity_statistics',
    'categorize_text_rule_based',
    'TextCategorizer',
    'categorize_dataframe',
    'get_category_statistics',
]
