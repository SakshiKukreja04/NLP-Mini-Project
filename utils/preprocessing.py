"""
Text Preprocessing Module
Handles cleaning, tokenization, and lemmatization
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def sanitize_for_gemini(text):
    """
    Aggressive sanitization for Gemini API to avoid safety filter blocks.
    Removes PII and problematic content while preserving readability.
    
    Args:
        text (str): Raw text
    
    Returns:
        str: Sanitized text safe for Gemini (min 10 chars)
    """
    if not text:
        return "no content"
    
    text = text.strip()
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r'http\S+|www\S+|https?\S+', '', text)
    
    # 3. Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # 4. Remove @mentions COMPLETELY
    text = re.sub(r'@[\w\-\.]+', '', text)
    text = re.sub(r'@', '', text)
    
    # 5. Remove hashtags
    text = re.sub(r'#[\w\-]+', '', text)
    text = re.sub(r'#', '', text)
    
    # 6. Replace problematic symbols (but keep basic punctuation)
    text = re.sub(r'[^\w\s\.\!\?\,\-\'\"]', ' ', text)
    
    # 7. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 8. Fallback: if text is too short, return min viable phrase
    if len(text.split()) < 3:
        return "unclear feedback"
    
    # 9. Limit length but preserve meaning
    words = text.split()
    if len(words) > 60:
        text = ' '.join(words[:60])
    
    return text if text else "no sentiment detected"


def clean_text(text):
    """
    Clean and preprocess text:
    - Lowercase
    - Remove URLs, mentions, hashtags
    - Remove punctuation
    - Tokenize
    - Remove stopwords
    - Lemmatize
    
    Args:
        text (str): Raw text
    
    Returns:
        str: Cleaned text
    """
    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # 3. Remove mentions (@user)
    text = re.sub(r'@\w+', '', text)

    # 4. Remove hashtags (#)
    text = re.sub(r'#', '', text)

    # 5. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # 6. Tokenization
    tokens = word_tokenize(text)

    # 7. Stopword removal + Lemmatization
    clean_tokens = []
    for word in tokens:
        if word not in stop_words:
            word = lemmatizer.lemmatize(word)
            clean_tokens.append(word)

    # 8. Join back to string
    return " ".join(clean_tokens)


def get_tokens(text):
    """Get tokens from text"""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    return tokens


def get_lemmas(tokens):
    """Get lemmas from tokens"""
    lemmas = []
    for word in tokens:
        if word not in stop_words:
            lemmas.append(lemmatizer.lemmatize(word))
    return lemmas


def get_ngrams(text_series, n=1, top_k=10):
    """
    Get N-grams from text
    
    Args:
        text_series (pd.Series): Series of texts
        n (int): N-gram size (1=unigram, 2=bigram, etc.)
        top_k (int): Return top K n-grams
    
    Returns:
        pd.DataFrame: DataFrame with ngrams and frequencies
    """
    vectorizer = CountVectorizer(ngram_range=(n, n))
    matrix = vectorizer.fit_transform(text_series)
    
    words = vectorizer.get_feature_names_out()
    counts = np.array(matrix.sum(axis=0)).flatten()
    
    ngram_df = pd.DataFrame({'ngram': words, 'frequency': counts})
    ngram_df = ngram_df.sort_values(by='frequency', ascending=False).head(top_k)
    
    # Laplace smoothing
    total_count = counts.sum()
    V = len(words)
    ngram_df['probability'] = (ngram_df['frequency'] + 1) / (total_count + V)
    
    return ngram_df


def get_word_frequency(text_data, top_k=20):
    """
    Get word frequencies from combined text with proper cleaning
    
    Args:
        text_data (str): Combined text
        top_k (int): Return top K words
    
    Returns:
        dict: Word frequency dict (cleaned, no mentions/URLs/stopwords)
    """
    if not text_data or text_data.strip() == "":
        return {}
    
    # Step 1: Lowercase
    text_data = text_data.lower()
    
    # Step 2: Remove URLs
    text_data = re.sub(r'http\S+|www\S+|https?\S+', '', text_data)
    
    # Step 3: Remove @mentions completely (they pollute word frequency)
    text_data = re.sub(r'@\w+', '', text_data)
    text_data = re.sub(r'@', '', text_data)
    
    # Step 4: Remove hashtags
    text_data = re.sub(r'#[\w\-]+', '', text_data)
    text_data = re.sub(r'#', '', text_data)
    
    # Step 5: Remove punctuation
    text_data = text_data.translate(str.maketrans('', '', string.punctuation))
    
    # Step 6: Tokenize
    tokens = word_tokenize(text_data)
    
    # Step 7: Remove stopwords and filter short words
    # Minimum word length = 3 characters for meaningful analysis
    filtered_words = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words and len(word) >= 3 and word.isalpha()
    ]
    
    if not filtered_words:
        return {}
    
    # Step 8: Count frequencies
    word_freq = Counter(filtered_words)
    return dict(word_freq.most_common(top_k))


def get_pos_tags(text):
    """
    Get POS (Part-of-Speech) tags for text
    
    Args:
        text (str): Input text
    
    Returns:
        list: List of tuples (word, POS_tag)
    """
    from nltk import pos_tag
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    pos_tags = pos_tag(tokens)
    return pos_tags


def get_pos_distribution(text_series):
    """
    Get POS tag distribution from a series of texts
    
    Args:
        text_series (pd.Series): Series of texts
    
    Returns:
        pd.DataFrame: DataFrame with POS tags and their frequencies
    """
    from nltk import pos_tag
    from collections import Counter
    
    all_pos_tags = []
    
    for text in text_series:
        pos_tagged = get_pos_tags(text)
        for word, tag in pos_tagged:
            all_pos_tags.append(tag)
    
    pos_counter = Counter(all_pos_tags)
    pos_df = pd.DataFrame(list(pos_counter.items()), columns=['POS Tag', 'Frequency'])
    pos_df = pos_df.sort_values('Frequency', ascending=False)
    
    return pos_df


def get_pos_tagged_dataframe(text_series, max_samples=5):
    """
    Create a DataFrame with text, tokens, lemmas, and POS tags
    
    Args:
        text_series (pd.Series): Series of texts
        max_samples (int): Maximum number of samples to process
    
    Returns:
        pd.DataFrame: DataFrame with columns: text, tokens, lemmas, pos_tags
    """
    from nltk import pos_tag
    
    data = []
    
    for idx, text in enumerate(text_series.head(max_samples)):
        tokens = get_tokens(text)
        lemmas = get_lemmas(tokens)
        pos_tagged = get_pos_tags(text)
        
        # Format POS tags as string for display
        pos_str = ', '.join([f"{word}/{tag}" for word, tag in pos_tagged])
        
        data.append({
            'text': text[:100] + '...' if len(text) > 100 else text,  # Truncate long text
            'tokens': ', '.join(tokens[:15]),  # First 15 tokens
            'lemmas': ', '.join(lemmas[:15]),  # First 15 lemmas
            'pos_tags': pos_str[:150] + '...' if len(pos_str) > 150 else pos_str  # Truncate POS
        })
    
    return pd.DataFrame(data)


def get_detailed_pos_table(text):
    """
    Create a detailed table with Sentence, Word, and POS Tag for each word
    
    Args:
        text (str): Input text
    
    Returns:
        pd.DataFrame: DataFrame with columns: Sentence, Word, POS Tag
    """
    from nltk import pos_tag
    
    # Clean text
    cleaned = clean_text(text)
    
    # Get tokens and POS tags for CLEANED text
    pos_tagged = get_pos_tags(text)
    
    data = []
    for word, tag in pos_tagged:
        data.append({
            'Sentence': cleaned,
            'Word': word,
            'POS Tag': tag
        })
    
    return pd.DataFrame(data)
