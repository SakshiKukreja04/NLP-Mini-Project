"""
Configuration and constants for InsightAI Dashboard
"""

# ==================== PROJECT INFO ====================
PROJECT_NAME = "InsightAI"
PROJECT_SUBTITLE = "NLP-Based Social Media Marketing Intelligence Dashboard"
PROJECT_VERSION = "1.0.0"

# ==================== DATASET CONFIG ====================
DATASET_NAME = "Twitter Airline Sentiment"
DATASET_SOURCE = "crowdflower/twitter-airline-sentiment"
DATA_FILE = "Tweets.csv"

# ==================== NLP CONFIG ====================
# Text preprocessing
REMOVE_URLS = True
REMOVE_MENTIONS = True
REMOVE_HASHTAGS = True
REMOVE_PUNCTUATION = True
LOWERCASE = True
REMOVE_STOPWORDS = True
LEMMATIZE = True

# N-gram configuration
DEFAULT_NGRAM_SIZE = 1
MAX_NGRAM_FEATURES = 5000
TOP_K_NGRAMS = 15

# ==================== MODEL CONFIG ====================
# Sentiment Analysis
SENTIMENT_MODELS = ['Naive Bayes', 'Logistic Regression', 'LSTM', 'BERT']
TF_IDF_MAX_FEATURES = 5000
TF_IDF_NGRAM_RANGE = (1, 2)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# LSTM configuration
LSTM_VOCAB_SIZE = 5000
LSTM_EMBEDDING_DIM = 64
LSTM_HIDDEN_DIM = 64
LSTM_MAX_LENGTH = 100
LSTM_EPOCHS = 3
LSTM_BATCH_SIZE = 32

# ==================== CATEGORIZATION CONFIG ====================
CATEGORIES = {
    "Complaint": ["delay", "bad", "worst", "late", "cancel", "lost", "issue", "problem", "refund", "damaged"],
    "Praise": ["good", "great", "excellent", "love", "amazing", "awesome", "thanks", "wonderful"],
    "Suggestion": ["should", "improve", "suggest", "recommend", "better", "enhance"],
    "Query": ["how", "what", "why", "when", "where", "?", "help"],
    "Spam": ["buy", "offer", "free", "click", "subscribe", "limited"]
}

# ==================== SUMMARIZATION CONFIG ====================
EXTRACTIVE_NUM_SENTENCES = 3
ABSTRACTIVE_MIN_LENGTH = 30
ABSTRACTIVE_MAX_LENGTH = 100
SUMMARIZATION_MODEL = "facebook/bart-large-cnn"

# ==================== NER CONFIG ====================
SPACY_MODEL = "en_core_web_sm"
ENTITY_COLORS = {
    'PERSON': '#fbb1a0',
    'ORG': '#74b9ff',
    'GPE': '#81ecec',
    'DATE': '#55efc4',
    'TIME': '#fdcb6e',
    'MONEY': '#6c5ce7',
    'PERCENT': '#a29bfe',
    'FACILITY': '#fab1a0',
    'PRODUCT': '#ff7675'
}

# ==================== VISUALIZATION CONFIG ====================
WORDCLOUD_WIDTH = 800
WORDCLOUD_HEIGHT = 400
WORDCLOUD_BACKGROUND = 'white'

CHART_HEIGHT = 400
CHART_WIDTH = 800

# ==================== UI CONFIG ====================
PAGE_TITLE = "InsightAI - NLP Dashboard"
PAGE_ICON = "🤖"
LAYOUT = "wide"
SIDEBAR_STATE = "expanded"

# ==================== CACHING CONFIG ====================
CACHE_TTL = 3600  # 1 hour in seconds
ENABLE_CACHING = True

# ==================== SENTIMENT LABELS ====================
SENTIMENT_LABELS = {
    'positive': '😊',
    'negative': '😞',
    'neutral': '😐'
}

# ==================== COLOR SCHEME ====================
COLORS = {
    'primary': '#667eea',
    'secondary': '#764ba2',
    'success': '#10b981',
    'warning': '#f59e0b',
    'danger': '#ef4444',
    'info': '#3b82f6'
}

# ==================== FONT SIZES ====================
FONT_SMALL = 12
FONT_MEDIUM = 14
FONT_LARGE = 16
FONT_XLARGE = 20

# ==================== SAMPLE TEXTS ====================
SAMPLE_TEXTS = {
    'preprocessing': "@DeltaAirlines The flight was delayed by 2 hours! #disappointed",
    'categorization': "This flight was amazing! Love the service.",
    'sentiment': "The airline staff was very rude and unhelpful.",
    'ner': "United Airlines flight from New York to Los Angeles was delayed. " +
           "Customer service manager John Smith apologized to all passengers.",
    'summarization': "The flight was delayed due to mechanical issues. The staff was helpful but there was confusion about rebooking. " +
                    "Overall the experience was frustrating but the compensation offered was fair.",
    'chatbot': "What are common complaints about airlines?"
}

# ==================== PROMPTING TEMPLATES ====================
PROMPTS = {
    'zero_shot': "Classify the sentiment of this tweet as positive, negative, or neutral:\n'{text}'",
    'few_shot': """Classify sentiment as positive, negative, or neutral.

Examples:
1. "Love this airline!" → positive
2. "Worst service ever" → negative
3. "Flight was ok" → neutral

Now classify: '{text}'""",
    'chain_of_thought': """Let's analyze the sentiment step by step:

Text: '{text}'

Step 1: Identify key words and phrases
Step 2: Determine sentiment indicators
Step 3: Consider context and nuance
Step 4: Make final classification

Sentiment: ?"""
}
