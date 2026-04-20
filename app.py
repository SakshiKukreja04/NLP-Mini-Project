"""
AirSense: Intelligent NLP System for Airline Sentiment & Feedback Analysis
Advanced interactive dashboard for comprehensive NLP analysis of airline customer feedback
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import json
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 🎯 Gemini API Integration
import google.generativeai as genai

# 🚀 Groq API Integration
from utils.summarization_groq import generate_airline_summary_groq

# Import our custom modules
from utils.preprocessing import clean_text, sanitize_for_gemini, get_tokens, get_lemmas, get_ngrams, get_word_frequency, get_pos_tags, get_pos_distribution, get_pos_tagged_dataframe, get_detailed_pos_table
from utils.sentiment import (
    SentimentAnalyzer, 
    create_model_comparison_chart, 
    create_confusion_matrix_chart,
    create_lstm_training_chart
)
from utils.summarization import extractive_summarization, abstractive_summarization, get_dataset_insights, generate_dataset_summary, improved_extractive_summarization, improved_abstractive_summarization, generate_airline_summaries, custom_summarization, classify_sentiment_simple
from utils.summarization_gemini import generate_airline_summary_gemini
from utils.ner import extract_entities, highlight_entities_html, get_entity_statistics, extract_entities_batch
from utils.categorization import categorize_text_rule_based, TextCategorizer, categorize_dataframe, get_category_statistics, get_confusion_matrix, get_all_category_wordclouds

# Configure Streamlit
st.set_page_config(
    page_title="AirSense - Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with improved theming
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600;700&display=swap');
    
    .main {
        padding: 0rem 0rem;
    }
    
    .stTitle {
        font-family: 'Poppins', sans-serif;
        color: #0a3d62 !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 12px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 40px;
        border-radius: 15px;
        margin-bottom: 25px;
        box-shadow: 0 8px 16px rgba(102, 126, 234, 0.3);
    }
    
    .section-header {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        padding: 20px;
        border-radius: 12px;
        margin: 20px 0;
    }
    
    .info-box {
        background-color: #f0f7ff;
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .success-box {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 15px;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)


# ==================== CACHING & DATA LOADING ====================

@st.cache_resource
def load_dataset():
    """Load dataset with caching"""
    try:
        import kagglehub
        path = kagglehub.dataset_download("crowdflower/twitter-airline-sentiment")
        file_path = os.path.join(path, "Tweets.csv")
        df = pd.read_csv(file_path)
        return df
    except:
        # Create sample data if kagglehub fails
        st.warning("Could not download dataset. Using sample data.")
        return pd.DataFrame({
            'text': ['Great flight!', 'Worst experience', 'Flight was ok'],
            'airline_sentiment': ['positive', 'negative', 'neutral'],
            'airline': ['United', 'Delta', 'American']
        })


@st.cache_data
def preprocess_dataset(df):
    """Preprocess dataset with caching"""
    df_processed = df.copy()
    df_processed['clean_text'] = df_processed['text'].apply(clean_text)
    return df_processed


@st.cache_resource
def create_sentiment_analyzer():
    """Create and cache sentiment analyzer"""
    return SentimentAnalyzer()


@st.cache_resource
def create_categorizer():
    """Create and cache text categorizer"""
    return TextCategorizer()


@st.cache_data
def get_airline_summary(airline_name, df, api_key, use_groq=False):
    """
    🎯 CACHED: Generate summary for a specific airline using Google Gemini or Groq API
    
    Uses Streamlit caching to avoid redundant API calls.
    Summary is generated only once per airline per session.
    
    Args:
        airline_name (str): Name of the airline
        df (pd.DataFrame): Full dataset
        api_key (str): Gemini or Groq API key
        use_groq (bool): Use Groq API if True, Gemini if False
    
    Returns:
        dict: Contains summary and metadata
    """
    try:
        # Validate API key
        if not api_key or api_key.strip() == "":
            return {
                "airline": airline_name,
                "summary": "❌ Error: API key not provided",
                "status": "error"
            }
        
        # Get airline data
        airline_data = df[df['airline'] == airline_name]
        
        if len(airline_data) == 0:
            return {
                "airline": airline_name,
                "summary": "❌ No reviews found for this airline",
                "review_count": 0,
                "status": "error"
            }
        
        # Sample up to 150 reviews
        sample_size = min(150, len(airline_data))
        sample_df = airline_data.sample(n=sample_size, random_state=42)
        
        # Clean each review
        cleaned_reviews = []
        for review in sample_df['text'].astype(str):
            cleaned = clean_text(review)
            if len(cleaned.split()) > 2:  # Only valid reviews
                cleaned_reviews.append(cleaned)
        
        if not cleaned_reviews:
            return {
                "airline": airline_name,
                "summary": "❌ No valid reviews after cleaning",
                "review_count": len(sample_df),
                "cleaned_count": 0,
                "status": "error"
            }
        
        # Classify by sentiment
        positive_reviews = []
        negative_reviews = []
        
        for review in cleaned_reviews:
            sentiment = classify_sentiment_simple(review)
            if sentiment == 'positive':
                positive_reviews.append(review)
            elif sentiment == 'negative':
                negative_reviews.append(review)
        
        # Combine reviews per sentiment (limit to 3000 chars)
        positive_text = " ".join(positive_reviews)[:3000]
        negative_text = " ".join(negative_reviews)[:3000]
        
        # Generate summaries using selected API
        if use_groq:
            positive_summary = "No significant positive feedback"
            if positive_text and len(positive_text.split()) > 5:
                positive_summary = generate_airline_summary_groq(
                    positive_text,
                    api_key.strip(),
                    summary_type="positive"
                )
                time.sleep(0.5)
            
            negative_summary = "No significant negative feedback"
            if negative_text and len(negative_text.split()) > 5:
                negative_summary = generate_airline_summary_groq(
                    negative_text,
                    api_key.strip(),
                    summary_type="negative"
                )
        else:  # Gemini
            positive_summary = "No significant positive feedback"
            if positive_text and len(positive_text.split()) > 5:
                positive_summary = generate_airline_summary_gemini(
                    positive_text,
                    api_key.strip(),
                    summary_type="positive"
                )
                time.sleep(1)
            
            negative_summary = "No significant negative feedback"
            if negative_text and len(negative_text.split()) > 5:
                negative_summary = generate_airline_summary_gemini(
                    negative_text,
                    api_key.strip(),
                    summary_type="negative"
                )
        
        return {
            "airline": airline_name,
            "positive_summary": positive_summary,
            "negative_summary": negative_summary,
            "review_count": len(sample_df),
            "cleaned_count": len(cleaned_reviews),
            "positive_count": len(positive_reviews),
            "negative_count": len(negative_reviews),
            "status": "success" if "Error" not in (positive_summary + negative_summary) else "partial"
        }
    
    except Exception as e:
        print(f"❌ Error in get_airline_summary: {e}")
        return {
            "airline": airline_name,
            "summary": f"❌ Error: {str(e)[:150]}",
            "review_count": 0,
            "status": "error"
        }


# ==================== UTILITY FUNCTIONS ====================

def display_metric(label, value, color="blue"):
    """Display a metric card"""
    st.metric(label, value)


def display_header(title, subtitle="", icon="✈️"):
    """Display header with improved styling"""
    st.markdown(f"""
    <div class="header">
        <h1 style="margin: 0; font-size: 35px; font-weight: 700;">{icon} {title}</h1>
        <p style="margin: 8px 0 0 0; font-size: 15px; opacity: 0.9;">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def create_wordcloud_visual(text):
    """Create and display wordcloud"""
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        return fig
    except:
        return None


# ==================== PAGE SECTIONS ====================

def page_overview():
    """1. Overview Section"""
    st.markdown("---")
    display_header("Project Overview", "AirSense: Intelligent NLP System for Airline Sentiment & Feedback Analysis", icon="✈️")
    
    st.markdown("""
    ### 📊 What is AirSense?
    AirSense is an advanced NLP system designed to analyze airline customer feedback using state-of-the-art natural language processing techniques. It provides deep insights into customer sentiment, complaints, and satisfaction patterns.
    
    ### 🔄 NLP Pipeline Steps:
    """)
    
    pipeline_steps = {
        "1️⃣ Data Loading": "Load Twitter airline sentiment dataset from Kaggle",
        "2️⃣ Text Preprocessing": "Clean, tokenize, lemmatize text data",
        "3️⃣ EDA & Visualizations": "Analyze word frequencies, word clouds, sentiment distribution",
        "4️⃣ Text Categorization": "Classify tweets into categories (Complaint, Praise, etc.)",
        "5️⃣ Sentiment Analysis": "Predict sentiment using ML and Deep Learning models",
        "6️⃣ Named Entity Recognition": "Extract entities (ORG, PERSON, GPE) from text",
        "7️⃣ Text Summarization": "Generate extractive and abstractive summaries",
        "8️⃣ Prompt Engineering": "Zero-shot, few-shot, and chain-of-thought prompting",
        "9️⃣ AI Chatbot": "Query the dataset using natural language"
    }
    
    cols = st.columns(3)
    for idx, (step, desc) in enumerate(pipeline_steps.items()):
        col = cols[idx % 3]
        with col:
            st.info(f"**{step}**\n{desc}")
    
    st.markdown("""
    ### 🎯 Key Features:
    - **Real-time Analysis**: Process live social media text
    - **Multiple Models**: Compare Naive Bayes, Logistic Regression, LSTM, and BERT
    - **Interactive Visualizations**: Charts, wordclouds, and entity highlighting
    - **Caching**: Fast computation with optimized caching
    - **User-Friendly UI**: Clean and intuitive interface
    """)


def page_dataset_explorer():
    """2. Dataset Explorer Section"""
    st.markdown("---")
    display_header("Dataset Explorer", "Explore Twitter airline sentiment data with detailed analytics", icon="📊")
    
    # Load dataset
    df = load_dataset()
    df_processed = preprocess_dataset(df)
    
    # ==================== KEY METRICS ====================
    st.markdown("### 📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Total Tweets", len(df))
    with col2:
        st.metric("✈️ Unique Airlines", df['airline'].nunique() if 'airline' in df.columns else 0)
    with col3:
        st.metric("📅 Date Range", "✓ Available")
    with col4:
        st.metric("🏷️ Features", len(df.columns))
    
    # ==================== DATASET INFO ====================
    st.markdown("### 📋 Dataset Information")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create dataset info dictionary
        dataset_info = {
            "Metric": ["Dataset Size", "Total Rows", "Total Columns", "Memory Usage", "Duplicate Rows", "Missing Values"],
            "Value": [
                f"{len(df) * len(df.columns)} cells",
                f"{len(df):,}",
                f"{len(df.columns)}",
                f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
                f"{df.duplicated().sum()}",
                f"{df.isnull().sum().sum()}"
            ]
        }
        info_df = pd.DataFrame(dataset_info)
        st.dataframe(info_df, width='stretch', hide_index=True)
        
        # Column descriptions
        st.markdown("**Column Details:**")
        col_info = {
            "Column": list(df.columns),
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Non-Null Count": [f"{df[col].notna().sum():,}" for col in df.columns]
        }
        col_df = pd.DataFrame(col_info)
        st.dataframe(col_df, width='stretch', hide_index=True)
    
    with col2:
        st.markdown("**Dataset Summary:**")
        st.info(f"""
        **📊 Overview**
        
        ✈️ **Airlines**: {df['airline'].nunique()} unique
        
        😊 **Sentiments**: {df['airline_sentiment'].nunique() if 'airline_sentiment' in df.columns else 'N/A'} types
        
        📝 **Avg Tweet Length**: {int(df['text'].str.len().mean())} chars
        
        🗓️ **Date Range**: Available
        """)
    
    # ==================== DOWNLOAD CSV ====================
    st.markdown("---")
    st.markdown("### 📥 Download Dataset")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create download button
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Full Dataset (CSV)",
            data=csv_data,
            file_name="airline_sentiment_dataset.csv",
            mime="text/csv",
            width='stretch',
            key="download_full_csv"
        )
    
    with col2:
        st.info(f"**Size**: {len(df):,} rows × {len(df.columns)} columns")
    
    # ==================== SENTIMENT DISTRIBUTION ====================
    st.markdown("---")
    st.markdown("### 📊 Sentiment Distribution")
    if 'airline_sentiment' in df.columns:
        sentiment_counts = df['airline_sentiment'].value_counts()
        col1, col2 = st.columns([2, 1])
        with col1:
            st.bar_chart(sentiment_counts)
        with col2:
            st.dataframe(sentiment_counts, width='stretch')
    
    # ==================== TOP 10 SAMPLE TWEETS ====================
    st.markdown("---")
    st.markdown("### 📝 Top 10 Sample Tweets")
    
    # Display top 10 with better formatting
    sample_tweets = df[['text', 'airline', 'airline_sentiment']].head(10).reset_index(drop=True)
    sample_tweets.index = sample_tweets.index + 1
    
    st.dataframe(sample_tweets, width='stretch')
    
    # Add expander to show more details
    with st.expander("📋 View Full Tweet Details (Top 10)"):
        for idx, row in df[['text', 'airline', 'airline_sentiment']].head(10).iterrows():
            sentiment = row['airline_sentiment']
            emoji = '😊' if sentiment == 'positive' else ('😞' if sentiment == 'negative' else '😐')
            
            st.markdown(f"""
            <div style="background: #f5f5f5; padding: 12px; border-radius: 8px; margin-bottom: 10px; border-left: 4px solid {'#28a745' if sentiment == 'positive' else ('#dc3545' if sentiment == 'negative' else '#ffc107')};">
                <p><strong>{emoji} {row['airline']}</strong> | {sentiment.upper()}</p>
                <p style="margin: 5px 0;"><em>{row['text'][:200]}{'...' if len(row['text']) > 200 else ''}</em></p>
            </div>
            """, unsafe_allow_html=True)
    
    # Store in session
    st.session_state.df = df
    st.session_state.df_processed = df_processed


def page_text_preprocessing():
    """3. Text Preprocessing Section"""
    st.markdown("---")
    display_header("Text Preprocessing", "Clean and normalize airline feedback text", icon="🧹")
    
    # Initialize session state for preprocessing input BEFORE creating widget
    if "preprocess_input" not in st.session_state:
        st.session_state.preprocess_input = "@DeltaAirlines The flight was delayed by 2 hours! #disappointed"
    
    # Load dataset for table display
    df = load_dataset()
    
    st.markdown("### 📊 Preprocessing Table - Dataset Sample")
    st.write("**Below are the first 5 tweets with their tokens and lemmas:**")
    
    # Create preprocessing table
    with st.spinner("Processing dataset samples..."):
        preprocess_table = get_pos_tagged_dataframe(df['text'], max_samples=5)
        # Display text, tokens, lemmas
        display_table = preprocess_table[['text', 'tokens', 'lemmas']].copy()
        display_table.columns = ['text', 'tokens', 'lemmas']
        display_table.index = range(len(display_table))  # Reset index to start from 0
        
        # Custom CSS for better table display
        st.markdown("""
        <style>
        .dataframe {
            width: 100%;
            border-collapse: collapse;
        }
        .dataframe thead {
            background-color: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.dataframe(display_table, width='stretch', height=300)
    
    st.markdown("---")
    st.markdown("### 📝 Interactive Text Preprocessing")
    st.write("**Enter text to see detailed preprocessing, tokenization, lemmatization, and POS tagging:**")
    
    # Define callback functions for buttons (executed BEFORE widget creation)
    def set_example_1():
        st.session_state.preprocess_input = "@SouthwestAir you're my early frontrunner for best airline!"
    
    def set_example_2():
        st.session_state.preprocess_input = "Terrible flight experience with rude staff #never_again"
    
    def clear_input():
        st.session_state.preprocess_input = ""
    
    # Input section with better UX
    col1, col2 = st.columns([3, 1])
    with col1:
        user_text = st.text_area("✏️ Paste or type text here:", 
                                 value=st.session_state.preprocess_input,
                                 height=100,
                                 key="preprocess_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        # Quick example buttons with callbacks
        st.button("📌 Example 1", width='stretch', key="example_preprocess_1", on_click=set_example_1)
        st.button("📌 Example 2", width='stretch', key="example_preprocess_2", on_click=set_example_2)
        st.button("🗑️ Clear", width='stretch', key="clear_preprocess", on_click=clear_input)
    
    # Process button
    process_button = st.button("⚙️ Process Text", width='stretch', key="process_btn", type="primary")
    
    if user_text and process_button:
        # Create two columns for before and after
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🧹 Original Text")
            st.info(user_text)
        
        with col2:
            cleaned = clean_text(user_text)
            st.markdown("#### ✨ Cleaned Text")
            st.info(cleaned)
        
        st.markdown("---")
        
        # Detailed POS table
        st.markdown("#### 🏷️ Detailed POS Tagging")
        st.write("**Sentence, Word, and POS Tag breakdown:**")
        
        with st.spinner("Preparing POS table..."):
            pos_table = get_detailed_pos_table(user_text)
            st.dataframe(pos_table, width='stretch', height=400)
        
        st.markdown("---")
        
        # Statistics
        st.markdown("#### 📊 Processing Statistics")
        tokens = get_tokens(user_text)
        lemmas = get_lemmas(tokens)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Original Length", len(user_text))
        with col2:
            cleaned_text = clean_text(user_text)
            st.metric("Cleaned Length", len(cleaned_text))
        with col3:
            st.metric("Tokens", len(tokens))
        with col4:
            st.metric("Lemmas", len(lemmas))


def page_eda_visualizations():
    """4. EDA & Visualizations Section"""
    st.markdown("---")
    display_header("EDA & Visualizations", "Explore data through visualizations")
    
    df = load_dataset()
    df_processed = preprocess_dataset(df)
    
    st.markdown("### 📊 N-gram Analysis")
    ngram_type = st.selectbox("Select N-gram type:", ("Unigram (1)", "Bigram (2)", "Trigram (3)"))
    
    n = int(ngram_type[-2])  # Extract number from parentheses
    with st.spinner("Analyzing n-grams..."):
        ngrams_df = get_ngrams(df_processed['clean_text'], n=n, top_k=15)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.bar_chart(data=ngrams_df.set_index('ngram')['frequency'])
        with col2:
            st.dataframe(ngrams_df[['ngram', 'frequency']], width='stretch')
    
    st.markdown("---")
    st.markdown("### 🏷️ POS (Part-of-Speech) Tagging Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### POS Tag Distribution")
        with st.spinner("Calculating POS tags..."):
            pos_dist = get_pos_distribution(df_processed['clean_text'])
            st.bar_chart(data=pos_dist.set_index('POS Tag')['Frequency'])
    
    with col2:
        st.markdown("#### Top POS Tags Table")
        st.dataframe(pos_dist.head(15), width='stretch')
    
    st.markdown("#### POS Tag Legend")
    pos_legend = {
        'NN': 'Noun, singular',
        'NNS': 'Noun, plural',
        'NNP': 'Proper noun, singular',
        'NNPS': 'Proper noun, plural',
        'VB': 'Verb, base form',
        'VBD': 'Verb, past tense',
        'VBG': 'Verb, gerund/present participle',
        'VBN': 'Verb, past participle',
        'VBP': 'Verb, non-3rd person singular present',
        'VBZ': 'Verb, 3rd person singular present',
        'JJ': 'Adjective',
        'JJR': 'Adjective, comparative',
        'JJS': 'Adjective, superlative',
        'RB': 'Adverb',
        'RBR': 'Adverb, comparative',
        'RBS': 'Adverb, superlative',
        'PRP': 'Personal pronoun',
        'PRP$': 'Possessive pronoun',
        'DT': 'Determiner',
        'IN': 'Preposition or subordinating conjunction',
        'CC': 'Coordinating conjunction',
        'CD': 'Cardinal number',
        'MD': 'Modal'
    }
    
    with st.expander("View POS Tag Legend"):
        for tag, desc in pos_legend.items():
            st.write(f"**{tag}**: {desc}")
    
    st.markdown("---")
    st.markdown("### ☁️ WordCloud")
    with st.spinner("Generating wordcloud..."):
        all_text = ' '.join(df_processed['clean_text'].astype(str))
        fig = create_wordcloud_visual(all_text)
        if fig:
            st.pyplot(fig)
    
    st.markdown("### 🎭 Sentiment Distribution by Airline")
    if 'airline' in df.columns and 'airline_sentiment' in df.columns:
        sentiment_airline = df.groupby('airline')['airline_sentiment'].value_counts().unstack(fill_value=0)
        st.bar_chart(sentiment_airline)


def page_text_categorization():
    """5. Text Categorization Section - ML-Based with Evaluation & Visualization"""
    st.markdown("---")
    display_header("Text Categorization", "ML-Based Text Classification with Logistic Regression")
    
    # ========== Methodology Section ==========
    st.markdown("### 📋 Methodology")
    st.info("""
    **Algorithm Used:** Logistic Regression with TF-IDF Vectorization
    
    **Process:**
    1. **TF-IDF Vectorization**: Convert texts to numerical features using Term Frequency-Inverse Document Frequency
    2. **Model Training**: Train Logistic Regression on full dataset with stratified split (80% train, 20% test)
    3. **Evaluation**: Calculate accuracy, precision, recall, F1-score, and confusion matrix
    4. **Category Analysis**: Generate word clouds for each category showing most frequent terms
    
    **Categories Used:**
    - Complaint: Negative feedback, delays, cancellations, issues
    - Praise: Positive feedback, satisfaction, compliments
    - Suggestion: Improvement proposals, recommendations
    - Query: Questions, help requests
    - Spam: Promotional content, advertisements
    - Other: Unclassified texts
    """)
    
    st.markdown("---")
    
    # ========== Single Text Prediction ==========
    st.markdown("### 🎯 Single Text Prediction")
    st.write("**Enter text to classify:**")
    
    # Initialize session state for categorization input BEFORE creating widget
    if "single_cat_input" not in st.session_state:
        st.session_state.single_cat_input = "This flight was delayed and the staff was unhelpful."
    
    # Define callback functions
    def set_complaint_example():
        st.session_state.single_cat_input = "Worst experience ever! Long delays and terrible service."
    
    def set_praise_example():
        st.session_state.single_cat_input = "Amazing flight and excellent customer service!"
    
    def clear_cat_input():
        st.session_state.single_cat_input = ""
    
    col1, col2 = st.columns([3, 1])
    with col1:
        user_text = st.text_area("✏️ Enter text to categorize:", 
                                 value=st.session_state.single_cat_input,
                                 height=80,
                                 key="single_cat_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("📌 Complaint", width='stretch', key="ex_complaint_cat", on_click=set_complaint_example)
        st.button("📌 Praise", width='stretch', key="ex_praise_cat", on_click=set_praise_example)
        st.button("🗑️ Clear", width='stretch', key="clear_single_cat", on_click=clear_cat_input)
    
    if st.button("🎯 Classify Now", width='stretch', key="classify_single_btn", type="primary"):
        if user_text:
            category = categorize_text_rule_based(user_text)
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("#### Predicted Category")
                st.success(f"**{category}**")
            with col2:
                # Map category to icon
                icons = {
                    "Complaint": "🚫",
                    "Praise": "👍",
                    "Suggestion": "💡",
                    "Query": "❓",
                    "Spam": "⚠️",
                    "Other": "📝"
                }
                icon = icons.get(category, "📂")
                st.write(f"{icon} Category: {category}")
    
    st.markdown("---")
    
    # ========== Model Training & Evaluation ==========
    st.markdown("### 🤖 Model Training & Evaluation")
    
    df = load_dataset()
    df_processed = preprocess_dataset(df)
    
    with st.spinner("Training ML model and calculating evaluation metrics..."):
        # Apply rule-based categorization
        df_processed['category'] = df_processed['clean_text'].apply(categorize_text_rule_based)
        
        # Train-test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            df_processed['clean_text'],
            df_processed['category'],
            test_size=0.2,
            random_state=42,
            stratify=df_processed['category']
        )
        
        # Train model
        model = create_categorizer()
        results = model.train(X_train, y_train, X_test, y_test)
        
        # Get predictions
        y_pred = results.get('test_predictions', model.predict_batch(X_test))
    
    # ========== Evaluation Metrics ==========
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Train Accuracy", f"{results['train_accuracy']:.2%}")
    with col2:
        st.metric("Test Accuracy", f"{results['test_accuracy']:.2%}")
    with col3:
        st.metric("Total Samples", len(df_processed))
    with col4:
        st.metric("Test Samples", len(X_test))
    
    st.markdown("#### Classification Report")
    st.text(results.get('classification_report', 'Classification report not available'))
    
    st.markdown("---")
    
    # ========== Confusion Matrix ==========
    st.markdown("### 🔢 Confusion Matrix")
    
    cm, labels = get_confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        # Display heatmap
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=True, ax=ax)
        ax.set_title('Confusion Matrix - Text Categorization', fontsize=14, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown("#### Matrix Details")
        st.dataframe(cm_df, width='stretch')
    
    st.markdown("---")
    
    # ========== Category Distribution ==========
    st.markdown("### 📊 Category Distribution")
    
    category_dist = df_processed['category'].value_counts()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.bar_chart(category_dist)
    with col2:
        st.dataframe(category_dist.to_frame('Count'), width='stretch')
    
    st.markdown("---")
    
    # ========== Category-Wise Word Clouds ==========
    st.markdown("### ☁️ Category-Wise Word Frequencies")
    st.write("**Top 20 words for each category (excluding stop words):**")
    
    with st.spinner("Generating category-wise word statistics..."):
        wordclouds = get_all_category_wordclouds(
            df_processed, 
            'category', 
            'clean_text'
        )
        
        # Create tabs for each category
        tabs = st.tabs(list(wordclouds.keys()))
        
        for tab, (category, words) in zip(tabs, wordclouds.items()):
            with tab:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Bar chart
                    if words:
                        word_df = pd.DataFrame(list(words.items()), columns=['Word', 'Frequency'])
                        st.bar_chart(word_df.set_index('Word')['Frequency'])
                
                with col2:
                    # Table
                    st.markdown(f"#### {category} - Top Words")
                    if words:
                        word_df = pd.DataFrame(list(words.items()), columns=['word', 'frequency'])
                        st.dataframe(word_df, width='stretch', height=300)


def page_sentiment_analysis():
    """6. Sentiment Analysis Section - Complete ML, DL, and Transformer Models"""
    st.markdown("---")
    display_header("Sentiment Analysis", "ML, LSTMs, BERT, and Pre-trained Models")
    
    # ========== Algorithms Used Section ==========
    st.markdown("### 📋 Algorithms Used")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🤖 Naive Bayes + Logistic Regression**
        - Algorithm: TF-IDF + Traditional ML
        - Speed: ⚡ Fast
        - Training: Seconds
        - Vectorizer: TF-IDF (1-2 grams)
        """)
    
    with col2:
        st.markdown("""
        **🧠 LSTM (Deep Learning)**
        - Architecture: Embedding → LSTM → Dense
        - Speed: ⏱️ Medium
        - Training: 30-60 seconds
        - Layers: Embedding(128) → LSTM(64) → Dense(32)
        """)
    
    with col3:
        st.markdown("""
        **🌐 BERT & Transformers**
        - Model: Fine-tuned BERT
        - Speed: 🐢 Slow
        - Training: 2-5 minutes
        - Pre-trained: Hugging Face
        """)
    
    st.markdown("---")
    
    # Single text prediction section
    st.markdown("### 🎯 Single Text Sentiment Prediction")
    
    # Initialize session state for sentiment input BEFORE creating widget
    if "sentiment_input" not in st.session_state:
        st.session_state.sentiment_input = "The airline staff was very rude and unhelpful."
    
    # Define callback functions
    def set_positive_example():
        st.session_state.sentiment_input = "Excellent service! Very satisfied with the flight."
    
    def set_negative_example():
        st.session_state.sentiment_input = "Terrible experience and very disappointed."
    
    def clear_sentiment_input():
        st.session_state.sentiment_input = ""
    
    col1, col2 = st.columns([3, 1])
    with col1:
        user_text = st.text_area("✏️ Enter text for sentiment analysis:",
                                value=st.session_state.sentiment_input,
                                height=100,
                                key="sentiment_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("😊 Positive", width='stretch', key="ex_pos_sent", on_click=set_positive_example)
        st.button("😞 Negative", width='stretch', key="ex_neg_sent", on_click=set_negative_example)
        st.button("🗑️ Clear", width='stretch', key="clear_sent", on_click=clear_sentiment_input)
    
    if st.button("📊 Analyze Sentiment", width='stretch', key="analyze_sentiment_btn", type="primary"):
        if user_text:
            analyzer = create_sentiment_analyzer()
            
            # Model selection
            model_choice = st.multiselect(
                "Select models to test:",
                ["Logistic Regression", "LSTM", "Pre-trained Transformer", "Fine-tuned BERT"],
                default=["Logistic Regression", "Pre-trained Transformer"]
            )
            
            col1, col2, col3 = st.columns(3)
            
            # Logistic Regression
            if "Logistic Regression" in model_choice:
                with col1:
                    sentiment, confidence = analyzer.predict_sentiment(user_text)
                    if sentiment:
                        st.success(f"**LR Sentiment**\n{sentiment}\n{confidence*100:.1f}%")
                    else:
                        st.info("LR: Model not trained")
            
            # LSTM
            if "LSTM" in model_choice:
                with col2:
                    if hasattr(st.session_state, 'lstm_trained') and st.session_state.lstm_trained:
                        sentiment, confidence = analyzer.predict_lstm_sentiment(user_text)
                        if sentiment:
                            st.success(f"**LSTM Sentiment**\n{sentiment}\n{confidence*100:.1f}%")
                        else:
                            st.info("LSTM: Error predicting")
                    else:
                        st.info("LSTM: Not trained yet")
            
            # Pre-trained Transformer
            if "Pre-trained Transformer" in model_choice:
                with col3:
                    with st.spinner("Loading..."):
                        try:
                            result = analyzer.get_transformer_sentiment(user_text)
                            if result:
                                st.success(f"**Transformer**\n{result['label']}\n{result['score']*100:.1f}%")
                            else:
                                st.info("Transformer: Unavailable")
                        except:
                            st.info("Transformer: Error")
    
    st.markdown("---")
    st.markdown("### 🚀 Model Training & Comparison")
    
    st.info("Select which models to train on the full dataset (⚠️ LSTM and BERT take longer)")
    
    models_to_train = st.multiselect(
        "Models to train:",
        ["Naive Bayes + LR", "LSTM (Deep Learning)", "Fine-tune BERT"],
        default=["Naive Bayes + LR"]
    )
    
    if st.button("🔄 Train Selected Models"):
        df = load_dataset()
        df_processed = preprocess_dataset(df)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            df_processed['clean_text'], 
            df_processed.get('airline_sentiment', 'positive'),
            test_size=0.2, random_state=42
        )
        
        analyzer = create_sentiment_analyzer()
        accuracies = {}
        predictions_dict = {}
        
        # Train traditional models (NB + LR)
        if "Naive Bayes + LR" in models_to_train:
            with st.spinner("Training Traditional Models (Naive Bayes + Logistic Regression)..."):
                results, X_test_vec, y_test_encoded = analyzer.train_traditional_models(
                    X_train, X_test, y_train, y_test
                )
                for model_name, model_results in results.items():
                    accuracies[model_name] = model_results['accuracy']
                    predictions_dict[model_name] = model_results['predictions']
                st.session_state.sentiment_results = results
                st.session_state.y_test_encoded = y_test_encoded
                st.session_state.X_test_texts = X_test.tolist() if hasattr(X_test, 'tolist') else list(X_test)
                st.session_state.y_test_texts = y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test)
                st.session_state.all_predictions = predictions_dict.copy()
            st.success("✅ Traditional models trained!")
        
        # Train LSTM
        if "LSTM (Deep Learning)" in models_to_train:
            with st.spinner("Training LSTM Model (this may take 30-60 seconds)..."):
                try:
                    history, y_pred_lstm, lstm_acc = analyzer.train_lstm_model(
                        X_train.tolist() if hasattr(X_train, 'tolist') else list(X_train),
                        X_test.tolist() if hasattr(X_test, 'tolist') else list(X_test),
                        y_train.tolist() if hasattr(y_train, 'tolist') else list(y_train),
                        y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test),
                        epochs=3,
                        batch_size=32
                    )
                    accuracies['LSTM'] = lstm_acc
                    if not hasattr(st.session_state, 'all_predictions'):
                        st.session_state.all_predictions = {}
                    st.session_state.all_predictions['LSTM'] = y_pred_lstm
                    st.session_state.lstm_trained = True
                    st.session_state.lstm_history = history
                    # Decode LSTM predictions
                    if analyzer.encoder:
                        lstm_pred_labels = analyzer.encoder.inverse_transform(y_pred_lstm)
                        st.session_state.all_predictions['LSTM_labels'] = lstm_pred_labels
                    st.success("✅ LSTM trained!")
                except Exception as e:
                    st.error(f"❌ LSTM training failed: {e}")
        
        # Train BERT
        if "Fine-tune BERT" in models_to_train:
            with st.spinner("Setting up BERT fine-tuning (this will take 2-5 minutes)..."):
                try:
                    # Import BERT module
                    from utils.bert_finetuning import BertFineTuner
                    
                    bert_tuner = BertFineTuner(num_labels=len(set(y_train)))
                    
                    # Prepare datasets
                    with st.spinner("Preparing BERT datasets..."):
                        train_dataset, test_dataset, encoder = bert_tuner.prepare_datasets(
                            X_train.tolist() if hasattr(X_train, 'tolist') else list(X_train),
                            y_train.tolist() if hasattr(y_train, 'tolist') else list(y_train),
                            test_size=0.0,  # Use all for training
                            random_state=42
                        )
                    
                    # Train BERT
                    with st.spinner("Fine-tuning BERT (this will take a few minutes)..."):
                        bert_tuner.train(train_dataset, test_dataset, epochs=2, batch_size=8)
                    
                    # Evaluate
                    bert_results = bert_tuner.evaluate(test_dataset)
                    bert_acc = bert_results.get('eval_accuracy', 0.0)
                    accuracies['BERT'] = bert_acc
                    
                    st.session_state.bert_model = bert_tuner
                    st.session_state.bert_trained = True
                    st.success("✅ BERT fine-tuned successfully!")
                    
                except Exception as e:
                    st.error(f"❌ BERT fine-tuning failed: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())
        
        # Display comparison
        if accuracies:
            st.markdown("---")
            st.markdown("### 📊 Model Accuracies")
            
            col1, col2 = st.columns([2, 1])
            with col1:
                fig = create_model_comparison_chart(accuracies, "All Models")
                st.pyplot(fig)
            
            with col2:
                st.markdown("**Accuracy Rankings:**")
                for i, (model, acc) in enumerate(sorted(accuracies.items(), key=lambda x: x[1], reverse=True), 1):
                    st.metric(f"#{i} {model}", f"{acc:.2%}")
            
            # Confusion matrices
            st.markdown("---")
            st.markdown("### 🔍 Detailed Analysis")
            
            for model_name, predictions in predictions_dict.items():
                if model_name in accuracies:
                    with st.expander(f"📈 {model_name} - Confusion Matrix & Details"):
                        fig = create_confusion_matrix_chart(
                            st.session_state.y_test_encoded if hasattr(st.session_state, 'y_test_encoded') else y_test,
                            predictions,
                            model_name
                        )
                        st.pyplot(fig)
            
            # LSTM training history
            if "LSTM (Deep Learning)" in models_to_train and hasattr(st.session_state, 'lstm_history'):
                with st.expander("📉 LSTM Training History"):
                    fig = create_lstm_training_chart(st.session_state.lstm_history)
                    st.pyplot(fig)
        
        st.markdown("---")
        st.markdown("### 📋 Dataset Predictions Comparison")
        st.write("**Model predictions on test dataset samples (showing first 100 samples):**")
        
        # Build comparison table
        if hasattr(st.session_state, 'X_test_texts') and hasattr(st.session_state, 'y_test_texts'):
            comparison_data = {
                'Text': st.session_state.X_test_texts[:100],
                'Actual': st.session_state.y_test_texts[:100]
            }
            
            # Add predictions from each model
            if hasattr(st.session_state, 'all_predictions'):
                all_pred = st.session_state.all_predictions
                
                # Naive Bayes and Logistic Regression (already encoded)
                if 'Naive Bayes' in all_pred and hasattr(analyzer, 'encoder'):
                    nb_labels = analyzer.encoder.inverse_transform(all_pred['Naive Bayes'][:100])
                    comparison_data['NB Prediction'] = nb_labels
                
                if 'Logistic Regression' in all_pred and hasattr(analyzer, 'encoder'):
                    lr_labels = analyzer.encoder.inverse_transform(all_pred['Logistic Regression'][:100])
                    comparison_data['LR Prediction'] = lr_labels
                
                # LSTM (already decoded if available)
                if 'LSTM_labels' in all_pred:
                    comparison_data['LSTM Prediction'] = all_pred['LSTM_labels'][:100]
            
            comparison_df = pd.DataFrame(comparison_data)
            
            # Truncate text for display
            comparison_df['Text'] = comparison_df['Text'].apply(lambda x: x[:80] + '...' if len(x) > 80 else x)
            
            st.dataframe(comparison_df, width='stretch', height=500)
            
            # Download button for CSV
            csv = comparison_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions (CSV)",
                data=csv,
                file_name="sentiment_predictions_comparison.csv",
                mime="text/csv"
            )



def page_summarization():
    """7. Text Summarization Section - Dataset Insights + Custom Summarization"""
    st.markdown("---")
    display_header("Text Summarization", "Dataset insights and custom text summarization with LLM")
    
    # ========== SECTION 0: AIRLINE-WISE SUMMARIES (NEW) ==========
    st.markdown("### ✈️ Airline-Wise Insights (LLM Summary)")
    st.write("**Generate focused summaries for each airline using AI analysis:**")
    
    col1, col2, col3 = st.columns([1.5, 1, 1])
    with col1:
        api_provider = st.radio(
            "API Provider:",
            ["🤖 Gemini", "⚡ Groq"],
            horizontal=True,
            help="Gemini: Feature-rich | Groq: Ultra-fast & reliable"
        )
    
    # API Key Input based on provider
    with col2:
        if "Gemini" in api_provider:
            api_key_input = st.text_input("🔑 Gemini API Key:", type="password", key="airline_api_key_gemini", 
                help="Get free API key at https://makersuite.google.com/app/apikey")
            groq_key_input = None
        else:
            groq_key_input = st.text_input("🔑 Groq API Key:", type="password", key="airline_api_key_groq", 
                help="Get free API key at https://console.groq.com/keys")
            api_key_input = None
    
    with col3:
        st.info("💡 Select API and enter key to generate summaries")
    
    # Initialize session state for cached summaries
    if "airline_summaries" not in st.session_state:
        st.session_state.airline_summaries = {}
    
    # ==================== AIRLINE BUTTON UI ====================
    st.markdown("### 🎯 Select Airline for On-Demand Summary")
    st.markdown("Click any airline to generate a personalized summary (cached for instant replay)")
    st.markdown("")
    
    # Define available airlines
    airlines = ["Virgin America", "United", "Southwest", "Delta", "US Airways", "American"]
    
    # Create 3-column layout for airline buttons
    cols = st.columns(3)
    selected_airline = None
    
    for idx, airline in enumerate(airlines):
        col = cols[idx % 3]
        with col:
            # Check if already cached
            is_cached = airline in st.session_state.airline_summaries
            cached_indicator = "💾" if is_cached else ""
            
            # Button with cache indicator
            if st.button(f"✈️ {airline} {cached_indicator}", key=f"btn_{airline}", width='stretch'):
                selected_airline = airline
    
    # ==================== GENERATE SUMMARY ON DEMAND ====================
    if selected_airline:
        st.markdown("---")
        
        # Check if already cached
        if selected_airline in st.session_state.airline_summaries:
            st.success(f"✅ Using cached summary for {selected_airline}")
            result = st.session_state.airline_summaries[selected_airline]
        else:
            # Generate new summary
            if "Gemini" in api_provider and (not api_key_input or api_key_input.strip() == ""):
                st.error("❌ Please enter your Gemini API key")
                st.warning("💡 To get an API key: Visit https://makersuite.google.com/app/apikey (free, no credit card required)")
            elif "Groq" in api_provider and (not groq_key_input or groq_key_input.strip() == ""):
                st.error("❌ Please enter your Groq API key")
                st.warning("💡 To get an API key: Visit https://console.groq.com/keys (free, no credit card required)")
            else:
                with st.spinner(f"🔄 Generating summary for {selected_airline}..."):
                    try:
                        df = load_dataset()
                        if "Gemini" in api_provider:
                            result = get_airline_summary(
                                selected_airline,
                                df,
                                api_key=api_key_input.strip(),
                                use_groq=False
                            )
                        else:  # Groq
                            result = get_airline_summary(
                                selected_airline,
                                df,
                                api_key=groq_key_input.strip(),
                                use_groq=True
                            )
                        
                        # Save to session state (cache it)
                        st.session_state.airline_summaries[selected_airline] = result
                        st.success(f"✅ Summary generated and cached!")
                    
                    except Exception as e:
                        st.error(f"❌ Failed to generate summary: {str(e)}")
                        result = None
        
        # ==================== DISPLAY SUMMARY ====================
        if result and result.get("status") == "success":
            st.markdown(f"### ✈️ {selected_airline}")
            
            # Display as two-column layout (positive | negative)
            col_pos, col_neg = st.columns(2)
            
            with col_pos:
                pos_is_extractive = "[Extractive Summary" in result.get('positive_summary', '')
                pos_badge = "📄 Extractive" if pos_is_extractive else "🤖 AI Generated"
                pos_bg = "linear-gradient(135deg, #11998e 0%, #38ef7d 100%)"
                
                st.markdown(f"""
                <div style="background: {pos_bg}; color: white; padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                    <h4 style="margin-top: 0;">😊 Positive Feedback</h4>
                    <p style="font-size: 13px; line-height: 1.7;">{result.get('positive_summary', 'No summary').replace("[Extractive Summary - LLM unavailable] ", "")}</p>
                    <p style="font-size: 11px; margin: 10px 0 0 0; opacity: 0.9;">From {result.get('positive_count', 0)} positive reviews • {pos_badge}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col_neg:
                neg_is_extractive = "[Extractive Summary" in result.get('negative_summary', '')
                neg_badge = "📄 Extractive" if neg_is_extractive else "🤖 AI Generated"
                neg_bg = "linear-gradient(135deg, #f5576c 0%, #ff7675 100%)"
                
                st.markdown(f"""
                <div style="background: {neg_bg}; color: white; padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                    <h4 style="margin-top: 0;">😞 Negative Feedback</h4>
                    <p style="font-size: 13px; line-height: 1.7;">{result.get('negative_summary', 'No summary').replace("[Extractive Summary - LLM unavailable] ", "")}</p>
                    <p style="font-size: 11px; margin: 10px 0 0 0; opacity: 0.9;">From {result.get('negative_count', 0)} negative reviews • {neg_badge}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Metrics
            st.markdown("---")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📋 Reviews Sampled", result.get('review_count', 0))
            with col2:
                st.metric("✨ Cleaned", result.get('cleaned_count', 0))
            with col3:
                st.metric("😊 Positive", result.get('positive_count', 0))
            with col4:
                st.metric("😞 Negative", result.get('negative_count', 0))
        
        elif result:
            st.error(f"❌ Error: {result.get('summary', 'Unknown error')}")
    
    # ==================== SHOW CACHED RESULTS ====================
    if st.session_state.airline_summaries:
        st.markdown("---")
        st.markdown("### 💾 Previously Generated Summaries (Cached)")
        
        # Display all cached summaries
        for airline, result in st.session_state.airline_summaries.items():
            if airline != selected_airline and result.get("status") == "success":
                with st.expander(f"✈️ {airline} • {result.get('positive_count', 0)} pos / {result.get('negative_count', 0)} neg"):
                    col_pos, col_neg = st.columns(2)
                    
                    with col_pos:
                        st.markdown("**😊 Positive:**")
                        st.caption(result.get('positive_summary', 'N/A').replace("[Extractive Summary - LLM unavailable] ", ""))
                    
                    with col_neg:
                        st.markdown("**😞 Negative:**")
                        st.caption(result.get('negative_summary', 'N/A').replace("[Extractive Summary - LLM unavailable] ", ""))
    
    # ==================== CLEAR CACHE OPTION ====================
    st.markdown("")
    col1, col2, col3 = st.columns([2, 1, 1])
    with col3:
        if st.button("🗑️ Clear Cache", help="Delete all cached summaries", width='stretch'):
            st.session_state.airline_summaries = {}
            st.success("✅ Cache cleared!")
    
    st.markdown("---")
    
    # ========== SECTION 1: DATASET-LEVEL SUMMARY ==========
    st.markdown("### 📊 Dataset Summary (LLM-Based Insights)")
    st.write("**High-level business insights from the entire airline feedback dataset:**")
    
    with st.spinner("Analyzing dataset and generating insights..."):
        df = load_dataset()
        df_processed = preprocess_dataset(df)
        
        try:
            # Extract insights
            insights = get_dataset_insights(df_processed)
            
            # Generate LLM-based summary
            dataset_summary = generate_dataset_summary(insights)
            
            # Display summary in a prominent box
            st.markdown("""
            <div style="background-color: #f0f7ff; border-left: 4px solid #667eea; padding: 15px; border-radius: 8px; margin: 10px 0;">
            """, unsafe_allow_html=True)
            
            st.write(dataset_summary)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Show supporting statistics
            with st.expander("📈 Dataset Statistics"):
                col1, col2, col3 = st.columns(3)
                
                sentiment_dist = insights.get('sentiment_distribution', {})
                
                with col1:
                    positive = sentiment_dist.get('positive', 0)
                    st.metric("😊 Positive", positive)
                
                with col2:
                    negative = sentiment_dist.get('negative', 0)
                    st.metric("😞 Negative", negative)
                
                with col3:
                    neutral = sentiment_dist.get('neutral', 0)
                    st.metric("😐 Neutral", neutral)
                
                # Show top words
                st.markdown("#### 🔤 Top Words in Dataset")
                top_words = dict(sorted(insights.get('top_words', {}).items(), 
                                       key=lambda x: x[1], reverse=True)[:15])
                
                if top_words:
                    word_df = pd.DataFrame(list(top_words.items()), columns=['Word', 'Frequency'])
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.bar_chart(word_df.set_index('Word')['Frequency'])
                    with col2:
                        st.write("")
                        st.dataframe(word_df, width='stretch', height=300)
                
                # Top negative words
                st.markdown("#### ⚠️ Top Complaints (Negative Words)")
                neg_words = insights.get('top_negative_words', {})
                if neg_words:
                    neg_df = pd.DataFrame(list(neg_words.items()), columns=['Word', 'Frequency'])
                    st.bar_chart(neg_df.set_index('Word')['Frequency'])
                
                # Top positive words
                st.markdown("#### ⭐ Top Positive Aspects")
                pos_words = insights.get('top_positive_words', {})
                if pos_words:
                    pos_df = pd.DataFrame(list(pos_words.items()), columns=['Word', 'Frequency'])
                    st.bar_chart(pos_df.set_index('Word')['Frequency'])
        
        except Exception as e:
            st.warning(f"Could not generate dataset summary: {str(e)}")
            st.info("Make sure your Gemini API key is set or check the connection.")
    
    st.markdown("---")
    
    
    # ========== SECTION 2: GEMINI CUSTOM TEXT SUMMARIZATION ==========
    st.markdown("### ✨ Gemini-Powered Custom Text Summarization")
    st.write("**Enter any text and get an AI-generated professional summary using Google Gemini:**")
    
    # Initialize session state for Gemini summarization
    if "gemini_custom_text" not in st.session_state:
        st.session_state.gemini_custom_text = ""
    
    if "gemini_api_key_custom" not in st.session_state:
        st.session_state.gemini_api_key_custom = ""
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        gemini_text_input = st.text_area(
            "📝 Enter text to summarize:",
            height=120,
            placeholder="Paste customer feedback, reviews, or any text here..."
        )
    
    with col2:
        st.markdown("#### 🔑 API Configuration")
        
        # API Provider Selection
        api_provider = st.radio(
            "Choose API Provider:",
            ["🤖 Gemini (Google)", "⚡ Groq (Fast)"],
            horizontal=False,
            help="Gemini: Feature-rich, may hit rate limits\nGroq: Ultra-fast, more reliable"
        )
        
        if "Gemini" in api_provider:
            gemini_api_key = st.text_input(
                "Gemini API Key:",
                type="password",
                placeholder="Your Gemini API key",
                help="https://makersuite.google.com/app/apikey",
                key="gemini_custom_key"
            )
            groq_api_key = None
        else:
            groq_api_key = st.text_input(
                "Groq API Key:",
                type="password",
                placeholder="Your Groq API key",
                help="https://console.groq.com/keys",
                key="groq_custom_key"
            )
            gemini_api_key = None
    
    if gemini_text_input and gemini_text_input.strip():
        st.info(f"📊 **Text Length:** {len(gemini_text_input)} chars • {len(gemini_text_input.split())} words")
        
        if st.button("🚀 Generate Summary", key="btn_summary", width='stretch'):
            if "Gemini" in api_provider and (not gemini_api_key or gemini_api_key.strip() == ""):
                st.error("❌ Please provide your Google Gemini API key")
                st.info("🔗 Get a free key: https://makersuite.google.com/app/apikey")
            elif "Groq" in api_provider and (not groq_api_key or groq_api_key.strip() == ""):
                st.error("❌ Please provide your Groq API key")
                st.info("🔗 Get a free key: https://console.groq.com/keys")
            else:
                with st.spinner(f"⏳ Generating summary with {api_provider}..."):
                    if "Gemini" in api_provider:
                        summary = generate_airline_summary_gemini(
                            gemini_text_input,
                            gemini_api_key.strip(),
                            summary_type="combined"
                        )
                    else:  # Groq
                        summary = generate_airline_summary_groq(
                            gemini_text_input,
                            groq_api_key.strip(),
                            summary_type="combined"
                        )
                    
                    # Display result
                    st.markdown("---")
                    st.markdown("### 📄 Generated Summary")
                    
                    if "Error" in summary or "❌" in summary:
                        st.error(summary)
                    elif "⚠️" in summary:
                        st.warning(summary)
                    else:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 12px;">
                            <p style="font-size: 16px; line-height: 1.8; margin: 0;">{summary}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Add copy button
                        st.text_area("📋 Copy summary:", value=summary, height=100, disabled=True, key="summary_output")
    
    st.markdown("---")
    
    
    # ========== SECTION 3: CUSTOM INPUT SUMMARIZATION (ENHANCED) ==========
    st.markdown("### 📝 Custom Text Summarization (Legacy Methods)")
    st.write("**Enter any paragraph to generate summaries using multiple methods:**")
    
    # Initialize session state for summarization input BEFORE creating widget
    if "summary_input" not in st.session_state:
        st.session_state.summary_input = "The flight was delayed due to mechanical issues. The staff was helpful but there was confusion about rebooking. Overall the experience was frustrating but the compensation offered was fair."
    
    # Define callback functions
    def set_summary_example_1():
        st.session_state.summary_input = "My flight was cancelled on short notice and the airline refused to provide compensation. I had to book an expensive alternative flight."
    
    def set_summary_example_2():
        st.session_state.summary_input = "The boarding process was smooth and efficient. The onboard service was excellent with friendly crew. Food quality was good and the flight was on time."
    
    def clear_summary_input():
        st.session_state.summary_input = ""
    
    col1, col2 = st.columns([3, 1])
    with col1:
        text_input = st.text_area("✏️ Paste text for summarization:", 
                                  height=150,
                                  value=st.session_state.summary_input,
                                  key="summary_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.button("📌 Example 1", width='stretch', key="ex_sum_1", on_click=set_summary_example_1)
        st.button("📌 Example 2", width='stretch', key="ex_sum_2", on_click=set_summary_example_2)
        st.button("🗑️ Clear", width='stretch', key="clear_sum", on_click=clear_summary_input)
    
    if text_input:
        st.info(f"📊 Input Length: {len(text_input)} characters | {len(text_input.split())} words")
        
        # ========== NEW: Multi-method selection ==========
        col1, col2, col3 = st.columns(3)
        
        use_extractive = col1.checkbox("🔍 Extractive", value=True, help="Extract key sentences (fast)")
        use_abstractive = col2.checkbox("🤖 Abstractive", value=True, help="Generate new sentences using AI")
        use_openrouter = col3.checkbox("🌐 OpenRouter LLM", value=False, help="Use Mistral model (requires API key)")
        
        col1, col2 = st.columns(2)
        with col1:
            summarize_btn = st.button("🚀 Generate Summaries", key="gen_summaries", width='stretch')
        
        with col2:
            if use_openrouter:
                api_key_input = st.text_input("OpenRouter API Key:", type="password", key="or_api_key", help="Get from openrouter.ai")
            else:
                api_key_input = ""
        
        if summarize_btn and text_input.strip():
            # Prepare methods list
            methods = []
            if use_extractive:
                methods.append("extractive")
            if use_abstractive:
                methods.append("abstractive")
            if use_openrouter and api_key_input:
                methods.append("openrouter")
            
            if not methods:
                st.error("❌ Please select at least one summarization method")
            else:
                with st.spinner("⏳ Generating summaries..."):
                    # Get API key from environment if not provided
                    openrouter_key = api_key_input or os.getenv("OPENROUTER_API_KEY", "")
                    
                    # Use custom summarization function
                    results = custom_summarization(text_input, methods=methods, api_key=openrouter_key if use_openrouter else None)
                    
                    if "error" in results:
                        st.error(f"❌ {results['error']}")
                    else:
                        # Display summaries side by side
                        successful_count = len([m for m in methods if m in results and results[m].get("status") == "success"])
                        
                        if successful_count > 0 or any(m in results for m in methods):
                            if successful_count > 0:
                                st.success(f"✅ Generated {successful_count} summary/ies")
                            
                            # Show original text
                            with st.expander("📄 Original Text", expanded=False):
                                st.text_area("Input:", text_input, height=150, disabled=True, key="orig_input")
                            
                            # Create columns for all methods (both success and failed)
                            result_cols = st.columns(len(methods))
                            col_idx = 0
                            
                            for method in methods:
                                if method in results and results[method].get("status") == "success":
                                    data = results[method]
                                    summary = data.get("summary", "")
                                    stats = data.get("compression_stats", {})
                                    
                                    with result_cols[col_idx]:
                                        method_title = {
                                            "extractive": "🔍 Extractive",
                                            "abstractive": "🤖 Abstractive (BART)",
                                            "openrouter": "🌐 OpenRouter (Mistral)"
                                        }.get(method, method.title())
                                        
                                        st.markdown(f"#### {method_title}")
                                        st.text_area("Summary:", summary, height=150, disabled=True, key=f"summary_{method}")
                                        
                                        reduction = stats.get('reduction_percentage', 0)
                                        if reduction >= 50:
                                            color = "green"
                                            status = "✅ Excellent"
                                        elif reduction >= 40:
                                            color = "green"
                                            status = "✅ Good"
                                        elif reduction >= 30:
                                            color = "orange"
                                            status = "⚠️ Adequate"
                                        else:
                                            color = "red"
                                            status = "❌ Minimal"
                                        
                                        st.markdown(f"""
                                        <div style="background: #f0f2f6; padding: 10px; border-radius: 8px; font-size: 12px;">
                                            <p style='color: {color}; margin: 0;'>{status}</p>
                                            <p style='margin: 3px 0;'><strong>{stats.get('original_words', 0)} → {stats.get('summary_words', 0)}</strong> words</p>
                                            <p style='margin: 3px 0;'><strong>{reduction:.0f}%</strong> reduction</p>
                                        </div>
                                        """, unsafe_allow_html=True)
                                
                                elif method in results:
                                    with result_cols[col_idx]:
                                        st.warning(f"❌ {method.title()} failed")
                                        if "error" in results[method]:
                                            st.caption(results[method]["error"])
                                
                                col_idx += 1
                        else:
                            for method in methods:
                                if method in results and results[method].get("status") == "failed":
                                    st.warning(f"❌ {method.title()}: {results[method].get('error', 'Unknown error')}")
        
        st.markdown("---")
        
        # Add tips section with sample texts
        with st.expander("💡 Summarization Tips & Methods"):
            st.markdown("""
            **🔍 Extractive Summarization:**
            - Extracts key sentences from the original text
            - Preserves original wording (no rephrasing)
            - Speed: ⚡ FAST
            - Best for: Reports, factual content, news
            - Reliability: ✅ Very reliable
            
            **🤖 Abstractive Summarization (BART Transformer):**
            - Generates new sentences capturing main ideas
            - May use different wording/phrasing
            - Speed: 🐢 SLOWER (uses local ML model)
            - Best for: Customer feedback, reviews, narrative text
            - Reliability: ✅ Reliable (local model)
            - Requires: ~1.6 GB for first-time download
            
            **🌐 OpenRouter LLM (Mistral Model):**
            - Uses advanced LLM for intelligent summarization
            - Generates high-quality, nuanced summaries
            - Speed: 🟡 MEDIUM (cloud API)
            - Best for: Complex feedback, multi-topic text
            - Reliability: ✅ Highly reliable
            - Requires: OpenRouter API key (free tier available)
            
            **Tips for better summaries:**
            - Use at least 50+ words for optimal results
            - Input text should be 2-3 paragraphs
            - Multi-sentence texts work better than single sentences
            - Try multiple methods to compare results
            
            ---
            
            ### 📋 Sample Test Texts (Copy & Paste to Test)
            
            **Sample 1: Negative Experience (Best for Abstractive)**
            ```
            I had a terrible experience with this airline. My flight was cancelled without proper notice, and customer service was unresponsive. I had to wait in long queues for hours, and no clear information was provided. The staff seemed unhelpful and disorganized, making the situation even worse. I had to rebook on another airline at my own expense, and the compensation offered was inadequate.
            ```
            
            **Sample 2: Mixed Experience**
            ```
            The flight was delayed by three hours due to mechanical issues. However, the airline staff was very professional and kept us updated throughout the process. They provided complimentary meals and refreshments while we waited. Once we boarded, the in-flight service was excellent with friendly crew members. Despite the initial delay, the overall experience improved significantly due to the staff's dedication.
            ```
            
            **Sample 3: Positive Experience**
            ```
            Excellent service from start to finish. The check-in process was smooth and quick. The cabin crew was friendly and attentive throughout the flight. The meals were delicious and the seat comfort was outstanding. The on-time performance was perfect. I would definitely fly with this airline again and recommend it to friends and family.
            ```
            
            **Sample 4: Complex Feedback**
            ```
            The booking process was intuitive and user-friendly. However, I was disappointed by the hidden charges that appeared at checkout. The customer service team eventually resolved my concerns after several calls. The flight itself was comfortable with good entertainment options. The baggage handling was efficient but took longer than expected. Overall, I had both positive and negative experiences that balanced each other out.
            ```
            """)
    else:
        st.info("👆 Enter text in the box above to generate a summary")


def page_named_entity_recognition():
    """8. Named Entity Recognition Section"""
    st.markdown("---")
    display_header("Named Entity Recognition", "Extract entities from text")
    
    # ==================== SECTION 1: Single Text NER ====================
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">🔹 SECTION 1: Single Text Analysis</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Extract entities from custom text</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state for NER
    if "ner_input" not in st.session_state:
        st.session_state.ner_input = "United Airlines flight from New York to Los Angeles was delayed. Customer service manager John Smith apologized to all passengers."
    
    # Define callback functions
    def set_ner_example_1():
        st.session_state.ner_input = "John Smith works at Microsoft in Seattle. He met with Sarah Johnson from Apple Inc."
    
    def set_ner_example_2():
        st.session_state.ner_input = "United Airlines operates flights from New York to Los Angeles, Chicago, and Denver. CEO Oscar Munoz announced new policies."
    
    def clear_ner_input():
        st.session_state.ner_input = ""
    
    st.markdown("### 📝 Enter Text")
    col1, col2 = st.columns([3, 1])
    with col1:
        ner_text = st.text_area("Paste text for NER:",
                               value=st.session_state.ner_input,
                               height=120,
                               key="ner_input_area")
    
    with col2:
        st.markdown("##### Quick Examples")
        st.button("📌 Example 1", width='stretch', key="ner_ex_1", on_click=set_ner_example_1)
        st.button("📌 Example 2", width='stretch', key="ner_ex_2", on_click=set_ner_example_2)
        st.button("🗑️ Clear", width='stretch', key="ner_clear", on_click=clear_ner_input)
    
    ner_text = st.session_state.ner_input
    
    if st.button("🔍 Extract Entities", width='stretch', type="primary", key="ner_process"):
        if ner_text.strip():
            with st.spinner("Extracting entities..."):
                entities = extract_entities(ner_text)
                
                if entities:
                    st.markdown("### 🏷️ Extracted Entities")
                    
                    # Display entities in a formatted way
                    entity_df = pd.DataFrame(entities)
                    st.dataframe(entity_df[['text', 'label']], width='stretch')
                    
                    # Highlight entities in text
                    st.markdown("### 🎨 Highlighted Text")
                    html_display = highlight_entities_html(ner_text)
                    st.markdown(html_display, unsafe_allow_html=True)
                    
                    # Entity statistics
                    st.markdown("### 📊 Entity Distribution")
                    entity_counts = entity_df['label'].value_counts()
                    st.bar_chart(entity_counts)
                else:
                    st.info("No entities found in the text.")
        else:
            st.warning("Please enter some text to extract entities.")
    
    st.markdown("---")
    
    # ==================== SECTION 2: Dataset-Wide NER ====================
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">🔷 SECTION 2: Dataset-Wide Entity Analysis</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Extract and analyze entities from all airline reviews</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📋 Top 10 Entities from Dataset")
    
    if st.button("🚀 Extract Entities from Dataset", width='stretch', type="secondary", key="ner_dataset"):
        with st.spinner("Extracting entities from all reviews... This may take a minute..."):
            try:
                # Load dataset
                df = load_dataset()
                
                # Sample for performance (first 1000 reviews)
                sample_size = min(1000, len(df))
                sample_texts = df['text'].head(sample_size).tolist()
                
                st.info(f"📊 Processing {sample_size} reviews from dataset...")
                
                # Extract entities using batch function
                from utils.ner import extract_entities_batch
                
                entities_df = extract_entities_batch(sample_texts)
                
                if len(entities_df) > 0:
                    # Display top 10 entities in the format of the attached image
                    st.markdown("### 📊 Top 10 Extracted Entities")
                    
                    # Get top 10 rows
                    top_entities = entities_df.head(10).reset_index(drop=True)
                    
                    # Rename columns for clarity
                    display_df = top_entities.rename(columns={
                        'text': 'Sentence',
                        'entity': 'Entity',
                        'label': 'Label'
                    })
                    
                    # Display table
                    st.dataframe(display_df[['Sentence', 'Entity', 'Label']], width='stretch')
                    
                    # Show full results option
                    st.markdown("---")
                    st.markdown(f"### 📈 Entity Statistics")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("🏷️ Total Entities", len(entities_df))
                    
                    with col2:
                        st.metric("📍 Unique Entity Types", entities_df['label'].nunique())
                    
                    with col3:
                        st.metric("📄 Entities per Review", f"{len(entities_df) / sample_size:.1f}")
                    
                    # Entity distribution by type
                    st.markdown("### 🎯 Entity Distribution by Type")
                    entity_type_dist = entities_df['label'].value_counts()
                    
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.bar_chart(entity_type_dist)
                    
                    with col2:
                        st.markdown("**Counts:**")
                        st.dataframe(entity_type_dist, width='stretch')
                    
                    # Most common entities
                    st.markdown("### 🌟 Top 15 Most Common Entities")
                    top_entities_by_freq = entities_df['entity'].value_counts().head(15)
                    
                    fig, ax = st.columns([2, 1])
                    with fig:
                        st.bar_chart(top_entities_by_freq)
                    
                    with ax:
                        st.markdown("**Frequency:**")
                        st.dataframe(top_entities_by_freq, width='stretch')
                    
                    # Download button for full results
                    st.markdown("---")
                    st.markdown("### 📥 Download Results")
                    
                    csv_data = entities_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download All Entities (CSV)",
                        data=csv_data,
                        file_name="ner_results_all_entities.csv",
                        mime="text/csv",
                        key="download_ner_csv"
                    )
                else:
                    st.warning("No entities found in the dataset sample.")
            
            except Exception as e:
                st.error(f"❌ Error extracting entities: {str(e)}")
                st.info("Make sure spaCy is installed: `pip install spacy` and `python -m spacy download en_core_web_sm`")
    
    # Add info section
    with st.expander("💡 NER Information"):
        st.markdown("""
        **Named Entity Recognition (NER) Detects:**
        
        | Entity Type | Example |
        |---|---|
        | **PERSON** | John Smith, CEO Oscar Munoz |
        | **ORG** | United Airlines, Microsoft, Apple Inc |
        | **GPE** | New York, Los Angeles, Chicago |
        | **DATE** | Today, tomorrow, next Monday |
        | **TIME** | 10:30 AM, evening, morning |
        | **MONEY** | $30, 100 dollars |
        | **PERCENT** | 50%, 100 percent |
        
        **Use Cases:**
        - Extract airline names mentioned in feedback
        - Identify people (staff members, decision makers)
        - Find locations (airports, destinations)
        - Detect temporal references (when issues occurred)
        """)


def page_insights_dashboard():
    """9. Insights Dashboard Section"""
    st.markdown("---")
    display_header("Insights Dashboard", "View comprehensive insights from analysis")
    
    df = load_dataset()
    df_processed = preprocess_dataset(df)
    
    # ==================== 1. SENTIMENT OVERVIEW (CORE) ====================
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">🔹 1. SENTIMENT OVERVIEW (CORE)</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Analyze overall sentiment distribution across the dataset</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key metrics
    st.markdown("### 📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Total Tweets", len(df))
    with col2:
        positive = (df['airline_sentiment'] == 'positive').sum() if 'airline_sentiment' in df.columns else 0
        st.metric("😊 Positive", positive)
    with col3:
        negative = (df['airline_sentiment'] == 'negative').sum() if 'airline_sentiment' in df.columns else 0
        st.metric("😞 Negative", negative)
    with col4:
        neutral = (df['airline_sentiment'] == 'neutral').sum() if 'airline_sentiment' in df.columns else 0
        st.metric("😐 Neutral", neutral)
    
    # ==================== PIE CHART - Positive/Negative/Neutral ====================
    st.markdown("### 📊 Sentiment Distribution (Pie Chart)")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if 'airline_sentiment' in df.columns:
            sentiment_dist = df['airline_sentiment'].value_counts()
            colors = {'positive': '#28a745', 'negative': '#dc3545', 'neutral': '#ffc107'}
            
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            colors_list = [colors.get(sentiment, '#999') for sentiment in sentiment_dist.index]
            wedges, texts, autotexts = ax.pie(
                sentiment_dist.values,
                labels=sentiment_dist.index.str.capitalize(),
                autopct='%1.1f%%',
                startangle=90,
                colors=colors_list,
                textprops={'fontsize': 12, 'weight': 'bold'}
            )
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_weight('bold')
            ax.set_title('Sentiment Distribution', fontsize=14, weight='bold', pad=20)
            st.pyplot(fig)
    
    with col2:
        st.markdown("**Statistics:**")
        for sentiment, count in sentiment_dist.items():
            percentage = (count / len(df)) * 100
            emoji = '😊' if sentiment == 'positive' else ('😞' if sentiment == 'negative' else '😐')
            st.metric(f"{emoji} {sentiment.capitalize()}", f"{count} ({percentage:.1f}%)")
    
    # ==================== BAR CHART - Count of sentiments ====================
    st.markdown("### 📊 Sentiment Counts (Bar Chart)")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.bar_chart(sentiment_dist)
    with col2:
        st.dataframe(sentiment_dist.reset_index().rename(columns={'index': 'Sentiment', 'airline_sentiment': 'Count'}), width='stretch')
    
    # Insight
    if negative > positive:
        negative_pct = (negative / len(df)) * 100
        st.markdown(f"""
        <div style="background: #fff3cd; padding: 15px; border-radius: 8px; border-left: 4px solid #ff6b6b;">
            <h4 style="margin-top: 0;">💡 Key Insight</h4>
            <p><strong>Majority of feedback is negative (~{negative_pct:.0f}%), indicating customer dissatisfaction.</strong></p>
            <small>This suggests potential issues in service quality, operations, or customer experience that need attention.</small>
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== AIRLINE-WISE SENTIMENT COMPARISON ====================
    st.markdown("### ✈️ Airline-Wise Sentiment Comparison")
    
    if 'airline' in df.columns and 'airline_sentiment' in df.columns:
        sentiment_by_airline = df.groupby(['airline', 'airline_sentiment']).size().unstack(fill_value=0)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.bar_chart(sentiment_by_airline)
        
        with col2:
            st.markdown("**Sentiment by Airline:**")
            sentiment_summary = df.groupby('airline')['airline_sentiment'].value_counts().unstack(fill_value=0)
            st.dataframe(sentiment_summary, width='stretch')
    
    st.markdown("---")
    
    # ==================== 2. KEY COMPLAINTS & PRAISE (VERY IMPORTANT) ====================
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">🔷 2. KEY COMPLAINTS & PRAISE (⭐ VERY IMPORTANT)</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Identify most common complaint themes and praise aspects</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Separate positive and negative texts
    negative_texts = df[df['airline_sentiment'] == 'negative']['text'].tolist() if 'airline_sentiment' in df.columns else []
    positive_texts = df[df['airline_sentiment'] == 'positive']['text'].tolist() if 'airline_sentiment' in df.columns else []
    
    col1, col2 = st.columns(2)
    
    # ==================== COMPLAINTS (NEGATIVE) ====================
    with col1:
        st.markdown("### 🔴 Complaints (Negative Feedback)")
        
        if negative_texts:
            negative_text_combined = ' '.join(negative_texts)
            negative_words = get_word_frequency(negative_text_combined, top_k=15)
            
            # Bar chart of negative words
            st.markdown("**Top Negative Words:**")
            negative_df = pd.DataFrame(list(negative_words.items()), columns=['Word', 'Frequency'])
            negative_df = negative_df.sort_values('Frequency', ascending=False).head(10)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(negative_df['Word'], negative_df['Frequency'], color='#dc3545')
            ax.set_xlabel('Frequency')
            ax.set_title('Top Negative Words in Complaints', fontsize=12, weight='bold')
            st.pyplot(fig)
            
            # Common complaint themes
            st.markdown("**Common Complaint Themes:**")
            complaint_themes = {
                '🚫 Delay/Late': sum(1 for text in negative_texts if any(word in text.lower() for word in ['delay', 'late', 'delayed'])),
                '❌ Cancellation': sum(1 for text in negative_texts if any(word in text.lower() for word in ['cancel', 'cancelled', 'cancellation'])),
                '😤 Customer Service': sum(1 for text in negative_texts if any(word in text.lower() for word in ['service', 'staff', 'rude', 'unfriendly'])),
                '💸 Price/Fees': sum(1 for text in negative_texts if any(word in text.lower() for word in ['price', 'expensive', 'fee', 'charge', 'money'])),
                '🎒 Baggage': sum(1 for text in negative_texts if any(word in text.lower() for word in ['baggage', 'luggage', 'bag', 'lost'])),
            }
            
            complaint_df = pd.DataFrame(list(complaint_themes.items()), columns=['Theme', 'Count'])
            complaint_df = complaint_df.sort_values('Count', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(complaint_df['Theme'], complaint_df['Count'], color='#dc3545', alpha=0.7)
            ax.set_ylabel('Number of Complaints')
            ax.set_title('Common Complaint Themes', fontsize=12, weight='bold')
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)
            
            # Insight
            top_complaint = complaint_df.iloc[0]
            st.markdown(f"""
            <div style="background: #f8d7da; padding: 12px; border-radius: 8px; border-left: 4px solid #dc3545;">
                <p><strong>💡 Key Insight:</strong> <strong>{top_complaint['Theme']}</strong> is the most frequent complaint theme with {int(top_complaint['Count'])} mentions.</p>
            </div>
            """, unsafe_allow_html=True)
    
    # ==================== PRAISE (POSITIVE) ====================
    with col2:
        st.markdown("### 🟢 Praise (Positive Feedback)")
        
        if positive_texts:
            positive_text_combined = ' '.join(positive_texts)
            positive_words = get_word_frequency(positive_text_combined, top_k=15)
            
            # Bar chart of positive words
            st.markdown("**Top Positive Words:**")
            positive_df = pd.DataFrame(list(positive_words.items()), columns=['Word', 'Frequency'])
            positive_df = positive_df.sort_values('Frequency', ascending=False).head(10)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(positive_df['Word'], positive_df['Frequency'], color='#28a745')
            ax.set_xlabel('Frequency')
            ax.set_title('Top Positive Words in Praise', fontsize=12, weight='bold')
            st.pyplot(fig)
            
            # Common praise themes
            st.markdown("**Common Praise Themes:**")
            praise_themes = {
                '👥 Staff Behavior': sum(1 for text in positive_texts if any(word in text.lower() for word in ['staff', 'friendly', 'helpful', 'polite', 'professional'])),
                '✈️ Smooth Boarding': sum(1 for text in positive_texts if any(word in text.lower() for word in ['boarding', 'smooth', 'process', 'efficient'])),
                '⏰ On-Time': sum(1 for text in positive_texts if any(word in text.lower() for word in ['on-time', 'punctual', 'on time'])),
                '🎉 Great Service': sum(1 for text in positive_texts if any(word in text.lower() for word in ['great', 'excellent', 'amazing', 'wonderful'])),
                '🪑 Comfort': sum(1 for text in positive_texts if any(word in text.lower() for word in ['comfortable', 'comfort', 'seat', 'nice'])),
            }
            
            praise_df = pd.DataFrame(list(praise_themes.items()), columns=['Theme', 'Count'])
            praise_df = praise_df.sort_values('Count', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(praise_df['Theme'], praise_df['Count'], color='#28a745', alpha=0.7)
            ax.set_ylabel('Number of Praises')
            ax.set_title('Common Praise Themes', fontsize=12, weight='bold')
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)
            
            # Insight
            top_praise = praise_df.iloc[0]
            st.markdown(f"""
            <div style="background: #d4edda; padding: 12px; border-radius: 8px; border-left: 4px solid #28a745;">
                <p><strong>💡 Key Insight:</strong> <strong>{top_praise['Theme']}</strong> is the most appreciated aspect with {int(top_praise['Count'])} mentions.</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ==================== 3. TREND & PATTERN ANALYSIS ====================
    st.markdown("""
    <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0;">🔹 3. TREND & PATTERN ANALYSIS</h2>
        <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Deep dive into airline performance and sentiment patterns</p>
    </div>
    """, unsafe_allow_html=True)
    
    if 'airline' in df.columns and 'airline_sentiment' in df.columns:
        # ==================== AIRLINE vs SENTIMENT HEATMAP ====================
        st.markdown("### 📊 Airline vs Sentiment Heatmap")
        
        # Create cross-tabulation
        airline_sentiment_crosstab = pd.crosstab(df['airline'], df['airline_sentiment'], normalize='index') * 100
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            import seaborn as sns
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.heatmap(airline_sentiment_crosstab, annot=True, fmt='.1f', cmap='RdYlGn', 
                       cbar_kws={'label': 'Percentage (%)'}, ax=ax, linewidths=1)
            ax.set_title('Sentiment Distribution by Airline (%)', fontsize=12, weight='bold')
            ax.set_xlabel('Sentiment')
            ax.set_ylabel('Airline')
            st.pyplot(fig)
        
        with col2:
            st.dataframe(airline_sentiment_crosstab.round(1), width='stretch')
        
        # ==================== MOST COMPLAINED AIRLINE ====================
        st.markdown("### 🔴 Most Complained Airline")
        
        col1, col2 = st.columns(2)
        
        with col1:
            negative_by_airline = df[df['airline_sentiment'] == 'negative']['airline'].value_counts()
            if len(negative_by_airline) > 0:
                most_complained = negative_by_airline.index[0]
                complaint_count = negative_by_airline.iloc[0]
                complaint_pct = (complaint_count / len(df[df['airline'] == most_complained])) * 100
                
                st.markdown(f"""
                <div style="background: #f8d7da; padding: 15px; border-radius: 8px;">
                    <h3 style="margin-top: 0;">✈️ {most_complained}</h3>
                    <p><strong>Negative Complaints:</strong> {complaint_count} ({complaint_pct:.1f}%)</p>
                    <small>This airline has the highest number of negative reviews.</small>
                </div>
                """, unsafe_allow_html=True)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.barh(negative_by_airline.head(10).index, negative_by_airline.head(10).values, color='#dc3545')
                ax.set_xlabel('Number of Complaints')
                ax.set_title('Top 10 Most Complained Airlines', fontsize=12, weight='bold')
                st.pyplot(fig)
        
        with col2:
            # ==================== MOST PRAISED AIRLINE ====================
            st.markdown("### 🟢 Most Praised Airline")
            
            positive_by_airline = df[df['airline_sentiment'] == 'positive']['airline'].value_counts()
            if len(positive_by_airline) > 0:
                most_praised = positive_by_airline.index[0]
                praise_count = positive_by_airline.iloc[0]
                praise_pct = (praise_count / len(df[df['airline'] == most_praised])) * 100
                
                st.markdown(f"""
                <div style="background: #d4edda; padding: 15px; border-radius: 8px;">
                    <h3 style="margin-top: 0;">✈️ {most_praised}</h3>
                    <p><strong>Positive Reviews:</strong> {praise_count} ({praise_pct:.1f}%)</p>
                    <small>This airline receives the most positive feedback.</small>
                </div>
                """, unsafe_allow_html=True)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.barh(positive_by_airline.head(10).index, positive_by_airline.head(10).values, color='#28a745')
                ax.set_xlabel('Number of Positive Reviews')
                ax.set_title('Top 10 Most Praised Airlines', fontsize=12, weight='bold')
                st.pyplot(fig)
        
        # ==================== RECOMMENDATIONS ====================
        st.markdown("---")
        st.markdown("### 🎯 Recommendations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Airlines needing improvement
            if len(negative_by_airline) > 0:
                worst_airline = negative_by_airline.index[0]
                st.markdown(f"""
                <div style="background: #fff3cd; padding: 12px; border-radius: 8px; border-left: 4px solid #ff6b6b;">
                    <p><strong>🔴 Action Item 1: Focus on {worst_airline}</strong></p>
                    <small>{worst_airline} has the highest negative sentiment, requiring immediate service improvement in operations, customer service, and on-time performance.</small>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            # Learn from top performers
            if len(positive_by_airline) > 0:
                best_airline = positive_by_airline.index[0]
                st.markdown(f"""
                <div style="background: #d4edda; padding: 12px; border-radius: 8px; border-left: 4px solid #28a745;">
                    <p><strong>🟢 Best Practice 1: Learn from {best_airline}</strong></p>
                    <small>Study {best_airline}'s operations to understand why they receive higher positive feedback and replicate best practices industry-wide.</small>
                </div>
                """, unsafe_allow_html=True)


def page_prompt_engineering():
    """10. Prompt Engineering with LLMs Section"""
    st.markdown("---")
    display_header("Prompt Engineering", "Demonstrate prompt strategies: Zero-shot, Few-shot, Chain-of-thought")
    
    # ==================== API PROVIDER SELECTION ====================
    provider_col1, provider_col2 = st.columns([2, 2])
    with provider_col1:
        api_provider = st.radio(
            "📡 Select API Provider:",
            ["🤖 Gemini", "⚡ Groq"],
            horizontal=True
        )
    
    # ==================== API KEY INPUT ====================
    if api_provider == "🤖 Gemini":
        col1, col2 = st.columns([3, 1])
        with col1:
            api_key_input = st.text_input(
                "🔑 Google Gemini API Key:",
                value=st.session_state.get("google_ai_key", ""),
                type="password",
                help="Get free key at https://aistudio.google.com/app/apikey (20 req/day)"
            )
            if api_key_input:
                st.session_state.google_ai_key = api_key_input
                current_api_key = api_key_input
        with col2:
            st.info("💰 FREE\n20/day")
    else:  # Groq
        col1, col2 = st.columns([3, 1])
        with col1:
            api_key_input = st.text_input(
                "🔑 Groq API Key:",
                value=st.session_state.get("groq_api_key", ""),
                type="password",
                help="Get free key at https://console.groq.com/keys (unlimited)"
            )
            if api_key_input:
                st.session_state.groq_api_key = api_key_input
                current_api_key = api_key_input
        with col2:
            st.info("⚡ UNLIMITED\nFAST")
    
    # ==================== Load Airline Dataset ====================
    df = load_dataset()
    if 'text' not in df.columns:
        st.error("❌ Dataset does not have 'text' column")
        return
    
    sample_size = min(5, len(df))
    sample_reviews = df.sample(n=sample_size, random_state=42)['text'].tolist()
    
    # ==================== SECTION 1: TEST ON SINGLE EXAMPLE ====================
    st.markdown("")
    with st.container():
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h2 style="color: white; margin: 0;">✨ SECTION 1: Test Custom Prompt</h2>
            <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">See how each strategy classifies a single review</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ==================== STRATEGY SELECTION ====================
    st.markdown("### 📋 Choose Strategy")
    
    prompt_type = st.radio(
        "Prompting Strategy:",
        ("🎯 Zero-shot", "📚 Few-shot", "🧠 Chain-of-thought"),
        horizontal=True
    )
    
    # ==================== PRE-DEFINED EXAMPLES ====================
    st.markdown("### 📝 Generated Prompt")
    
    # Define example prompts with DIFFERENT sentences for each strategy
    if "Zero-shot" in prompt_type:
        example_text = "The boarding process was smooth and staff was very helpful"
        prompt_template = """You are a strict sentiment classifier. Classify the sentiment as ONE WORD ONLY: POSITIVE, NEGATIVE, or NEUTRAL.

Review: "{text}"

Output ONLY the sentiment word (POSITIVE, NEGATIVE, or NEUTRAL). No explanations.
Sentiment:"""
    
    elif "Few-shot" in prompt_type:
        example_text = "Flight was delayed but crew handled it professionally"
        prompt_template = """Classify airline review sentiment. Return ONLY sentiment word: POSITIVE, NEGATIVE, or NEUTRAL.

Examples:
- "Great flight and excellent service" → POSITIVE
- "Terrible experience, never flying again" → NEGATIVE
- "Average flight, nothing special" → NEUTRAL

Review: "{text}"

Output only: POSITIVE, NEGATIVE, or NEUTRAL
Sentiment:"""
    
    else:  # Chain-of-thought
        example_text = "Seat was comfortable but food quality was poor"
        prompt_template = """Analyze the sentiment of this airline review step by step, then output ONLY the final classification.

Review: "{text}"

Step 1: Extract positive aspects mentioned
Step 2: Extract negative aspects mentioned
Step 3: Determine which aspect dominates
Step 4: Output ONLY: POSITIVE, NEGATIVE, or NEUTRAL (no other text)

Classification:"""
    
    # Show the prompt
    final_prompt = prompt_template.format(text=example_text)
    st.code(final_prompt, language="text")
    
    # ==================== TEST ON EXAMPLE ====================
    st.markdown("### 🎯 Results for This Example")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        test_example = st.button("▶️ Test on This Example", width='stretch', key="test_example")
    with col2:
        st.markdown("<div style='text-align: center; padding-top: 8px;'><small>Input: <code>" + example_text[:40] + "...</code></small></div>", unsafe_allow_html=True)
    
    if test_example:
        api_key = api_key_input.strip() if api_key_input else (
            st.session_state.get("groq_api_key", "") if api_provider == "⚡ Groq" 
            else st.session_state.get("google_ai_key", "")
        )
        
        if not api_key:
            st.error(f"❌ Please enter your {api_provider} API key first")
        else:
            with st.spinner("🤔 Getting LLM response..."):
                try:
                    if api_provider == "🤖 Gemini":
                        # Use Gemini API
                        from utils.google_ai import GoogleAIClient
                        client = GoogleAIClient(api_key)
                        sanitized_example = sanitize_for_gemini(example_text)
                        response = client.generate_response(final_prompt, max_tokens=50, temperature=0.05)
                    else:
                        # Use Groq API
                        from utils.summarization_groq import query_dataset_groq
                        response = query_dataset_groq(f"{final_prompt}", "", api_key)
                    
                    response_upper = response.strip().upper()
                    
                    # Robust sentiment extraction
                    if "POSITIVE" in response_upper:
                        sentiment = "✅ POSITIVE"
                        color = "#28a745"
                    elif "NEGATIVE" in response_upper:
                        sentiment = "❌ NEGATIVE"
                        color = "#dc3545"
                    elif "NEUTRAL" in response_upper:
                        sentiment = "🔷 NEUTRAL"
                        color = "#ffc107"
                    else:
                        sentiment = f"❓ {response_upper[:20]}"
                        color = "#6c757d"
                    
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col1:
                        st.write("")
                    with col2:
                        if api_provider == "🤖 Gemini":
                            st.markdown(f"""
                            <div style="background: {color}; color: white; padding: 15px; border-radius: 8px; text-align: center;">
                                <h3 style="margin: 0;">{sentiment}</h3>
                                <small>Original: {example_text[:40]}...</small>
                                <br/>
                                <small>Sanitized: {sanitized_example[:40]}...</small>
                                <br/>
                                <small>API Response: {response[:50]}</small>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div style="background: {color}; color: white; padding: 15px; border-radius: 8px; text-align: center;">
                                <h3 style="margin: 0;">{sentiment}</h3>
                                <small>Input: {example_text[:40]}...</small>
                                <br/>
                                <small>Model: llama-3.3-70b-versatile</small>
                                <br/>
                                <small>Response: {response[:50]}</small>
                            </div>
                            """, unsafe_allow_html=True)
                    with col3:
                        st.write("")
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)[:150]}")
    
    # ==================== SECTION 2: TEST ON DATASET ====================
    st.markdown("")
    st.markdown("---")
    with st.container():
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h2 style="color: white; margin: 0;">🚀 SECTION 2: Test on Dataset</h2>
            <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Classify 5 real airline reviews from the dataset</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Batch Classification")
    col1, col2 = st.columns([1, 2])
    with col1:
        test_dataset = st.button("🎯 Classify 5 Dataset Reviews", width='stretch', key="test_dataset")
    with col2:
        method_choice = st.radio("LLM Method:", ["🤖 Local (Free)", "💎 Gemini API", "⚡ Groq", "🌐 OpenRouter Mistral"], horizontal=True)
    
    # Initialize API key variables
    openrouter_api_key = ""
    groq_api_key = ""
    
    # Show appropriate info and API key input
    col1, col2 = st.columns([1, 1])
    with col1:
        if method_choice == "🤖 Local (Free)":
            st.info("✅ No API costs\n⚡ Fast & local")
        elif method_choice == "💎 Gemini API":
            st.info("⚠️ Uses 5 requests/day\n(Free tier: 20/day)")
        elif method_choice == "⚡ Groq":
            st.info("⚡ UNLIMITED\nVERY FAST")
        else:  # OpenRouter Mistral
            st.info("💰 Paid API\n✨ Premium quality")
    
    with col2:
        if method_choice == "⚡ Groq":
            groq_api_key = st.text_input(
                "Groq API Key:",
                value=st.session_state.get("groq_api_key", ""),
                type="password",
                key="prompt_eng_groq_key",
                help="Get from https://console.groq.com/keys (unlimited FREE)"
            )
            if groq_api_key:
                st.session_state.groq_api_key = groq_api_key
        elif method_choice == "🌐 OpenRouter Mistral":
            openrouter_api_key = st.text_input(
                "OpenRouter API Key:",
                value=st.session_state.get("openrouter_key", ""),
                type="password",
                key="prompt_eng_or_key",
                help="Get from https://openrouter.ai (freemium: $0.30/month)"
            )
            if openrouter_api_key:
                st.session_state.openrouter_key = openrouter_api_key
    
    if test_dataset:
        if method_choice == "🤖 Local (Fast, Free)":
            # USE LOCAL HUGGINGFACE MODEL - NO API QUOTA ISSUES
            with st.spinner("Loading local sentiment classifier..."):
                try:
                    from transformers import pipeline
                    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
                    
                    results = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, review in enumerate(sample_reviews):
                        status_text.text(f"Processing review {idx+1}/{sample_size}...")
                        progress_bar.progress((idx+1) / sample_size)
                        
                        try:
                            # Sanitize text
                            sanitized_review = sanitize_for_gemini(review)
                            
                            if not sanitized_review or len(sanitized_review.split()) < 2:
                                results.append({
                                    "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                    "Cleaned": "⚠️ Too short",
                                    "Sentiment": "SKIP",
                                    "Confidence": "N/A"
                                })
                                continue
                            
                            # Classify with HuggingFace
                            result = classifier(sanitized_review, ["positive", "negative", "neutral"])
                            sentiment = result['labels'][0].upper()
                            confidence = f"{result['scores'][0]:.1%}"
                            
                            results.append({
                                "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                "Cleaned": sanitized_review[:50] + "..." if len(sanitized_review) > 50 else sanitized_review,
                                "Sentiment": sentiment,
                                "Confidence": confidence
                            })
                        except Exception as e:
                            results.append({
                                "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                "Cleaned": "ERROR",
                                "Sentiment": "ERROR",
                                "Confidence": str(e)[:30]
                            })
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    if results:
                        st.markdown("### 📋 Classification Results (Local Model)")
                        df_results = pd.DataFrame(results)
                        
                        # Color code
                        def color_sentiment(val):
                            if val == "POSITIVE":
                                return "background-color: #d4edda; color: #155724;"
                            elif val == "NEGATIVE":
                                return "background-color: #f8d7da; color: #721c24;"
                            elif val == "NEUTRAL":
                                return "background-color: #fff3cd; color: #856404;"
                            else:
                                return "background-color: #e2e3e5; color: #383d41;"
                        
                        styled_df = df_results.style.applymap(color_sentiment, subset=['Sentiment'])
                        st.dataframe(styled_df, width='stretch', hide_index=True)
                        
                        # Stats
                        df_valid = df_results[(df_results['Sentiment'] != 'ERROR') & (df_results['Sentiment'] != 'SKIP')]
                        
                        if len(df_valid) > 0:
                            st.markdown("### 📈 Statistics")
                            positive_count = len(df_valid[df_valid['Sentiment'] == 'POSITIVE'])
                            negative_count = len(df_valid[df_valid['Sentiment'] == 'NEGATIVE'])
                            neutral_count = len(df_valid[df_valid['Sentiment'] == 'NEUTRAL'])
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("😊 Positive", positive_count)
                            with col2:
                                st.metric("😞 Negative", negative_count)
                            with col3:
                                st.metric("😐 Neutral", neutral_count)
                            
                            # Chart
                            if len(df_valid) > 0:
                                sentiment_counts = df_valid['Sentiment'].value_counts()
                                if len(sentiment_counts) > 0:
                                    st.markdown("### 📊 Distribution")
                                    chart_data = pd.DataFrame({
                                        'Sentiment': sentiment_counts.index,
                                        'Count': sentiment_counts.values
                                    })
                                    st.bar_chart(chart_data.set_index('Sentiment'))
                        
                        st.success("✅ Classification complete! No API quota used.")
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("💡 Install: `pip install transformers torch`")
        
        elif method_choice == "💎 Gemini API":
            # GEMINI API METHOD (with better error handling)
            api_key = api_key_input.strip() if api_key_input else st.session_state.get("google_ai_key", "")
            
            if not api_key:
                st.error("❌ Please enter your Google Gemini API key first")
            else:
                from utils.google_ai import GoogleAIClient
                import re
                
                client = GoogleAIClient(api_key)
                
                def normalize_sentiment(raw_response):
                    """Robustly extract and normalize sentiment from LLM response."""
                    if not raw_response:
                        return "ERROR"
                    
                    text = raw_response.strip().upper()
                    
                    # Direct matches
                    if text in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return text
                    
                    # Partial matches
                    if "POSITIVE" in text or "POS" in text:
                        return "POSITIVE"
                    if "NEGATIVE" in text or "NEG" in text:
                        return "NEGATIVE"
                    if "NEUTRAL" in text or "NEU" in text or text in ["NEUTRAL", "MIX", "MIXED", "NE"]:
                        return "NEUTRAL"
                    
                    # Fallback: first word
                    first_word = text.split()[0] if text.split() else ""
                    if first_word in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return first_word
                    
                    return "ERROR"
                
                results = []
                errors = 0
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, review in enumerate(sample_reviews):
                    status_text.text(f"Processing review {idx+1}/{sample_size}...")
                    progress_bar.progress((idx+1) / sample_size)
                    
                    try:
                        # SANITIZE TEXT AGGRESSIVELY FOR GEMINI (removes @mentions, URLs, etc.)
                        sanitized_review = sanitize_for_gemini(review)
                        
                        # Check if sanitization produced viable text
                        if not sanitized_review or len(sanitized_review.split()) < 2:
                            results.append({
                                "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                "Cleaned": "⚠️ Text too short after cleaning",
                                "Sentiment": "SKIP",
                                "API Response": "Insufficient content"
                            })
                            continue
                        
                        current_prompt = prompt_template.format(text=sanitized_review)
                        response = client.generate_response(current_prompt, max_tokens=50, temperature=0.05)
                        
                        # Robust sentiment parsing
                        sentiment = normalize_sentiment(response)
                        
                        results.append({
                            "Original Review": review[:50] + "..." if len(review) > 50 else review,
                            "Cleaned": sanitized_review[:50] + "..." if len(sanitized_review) > 50 else sanitized_review,
                            "Sentiment": sentiment,
                            "API Response": response[:40] if response else "Empty"
                        })
                    
                    except Exception as e:
                        error_msg = str(e)
                        
                        if "quota" in error_msg.lower() or "Daily Quota" in error_msg or "ResourceExhausted" in error_msg:
                            st.error(f"❌ Daily Quota Exceeded - Processed {idx} reviews only")
                            progress_bar.empty()
                            status_text.empty()
                            if results:
                                break
                            else:
                                return
                        else:
                            errors += 1
                            results.append({
                                "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                "Cleaned": "N/A",
                                "Sentiment": "ERROR",
                                "API Response": str(e)[:40]
                            })
                
                progress_bar.empty()
                status_text.empty()
                
                if results:
                    # Display results table
                    st.markdown("### 📋 Classification Results (With Cleaned Text)")
                    df_results = pd.DataFrame(results)
                    
                    # Color code the results
                    def color_sentiment(val):
                        if val == "POSITIVE":
                            return "background-color: #d4edda; color: #155724;"
                        elif val == "NEGATIVE":
                            return "background-color: #f8d7da; color: #721c24;"
                        elif val == "NEUTRAL":
                            return "background-color: #fff3cd; color: #856404;"
                        elif val == "SKIP":
                            return "background-color: #e7e8ea; color: #666; font-style: italic;"
                        else:
                            return "background-color: #e2e3e5; color: #383d41;"
                    
                    styled_df = df_results.style.applymap(color_sentiment, subset=['Sentiment'])
                    st.dataframe(styled_df, width='stretch', hide_index=True)
                    
                    # Show statistics
                    df_valid = df_results[(df_results['Sentiment'] != 'ERROR') & (df_results['Sentiment'] != 'SKIP')]
                    
                    if len(df_valid) > 0:
                        st.markdown("### 📈 Statistics")
                        
                        positive_count = len(df_valid[df_valid['Sentiment'] == 'POSITIVE'])
                        negative_count = len(df_valid[df_valid['Sentiment'] == 'NEGATIVE'])
                        neutral_count = len(df_valid[df_valid['Sentiment'] == 'NEUTRAL'])
                        error_count = len(df_results[df_results['Sentiment'] == 'ERROR'])
                        skip_count = len(df_results[df_results['Sentiment'] == 'SKIP'])
                        
                        col1, col2, col3, col4, col5 = st.columns(5)
                        with col1:
                            st.metric("😊 Positive", positive_count)
                        with col2:
                            st.metric("😞 Negative", negative_count)
                        with col3:
                            st.metric("😐 Neutral", neutral_count)
                        with col4:
                            st.metric("⏭️ Skipped", skip_count)
                        with col5:
                            st.metric("⚠️ Errors", error_count)
                        
                        # Chart (only for classified ones)
                        if len(df_valid) > 0:
                            sentiment_counts = df_valid['Sentiment'].value_counts()
                            if len(sentiment_counts) > 0:
                                st.markdown("### 📊 Distribution (Classified Only)")
                                chart_data = pd.DataFrame({
                                    'Sentiment': sentiment_counts.index,
                                    'Count': sentiment_counts.values
                                })
                                st.bar_chart(chart_data.set_index('Sentiment'))
                    
                    # Show warning if too many errors
                    error_count = len(df_results[df_results['Sentiment'] == 'ERROR'])
                    skip_count = len(df_results[df_results['Sentiment'] == 'SKIP'])
                    
                    if error_count > 0:
                        st.warning(f"⚠️ {error_count} classification(s) failed. These reviews may contain sensitive content.")
                    if skip_count > 0:
                        st.info(f"ℹ️ {skip_count} review(s) skipped - text too short after removing @mentions/URLs.")
        
        elif method_choice == "⚡ Groq":
            # ==================== GROQ API METHOD ====================
            gr_key = groq_api_key.strip() if groq_api_key else st.session_state.get("groq_api_key", "")
            
            if not gr_key:
                st.error("❌ Please enter your Groq API key first")
            else:
                from utils.summarization_groq import query_dataset_groq
                
                def normalize_sentiment(raw_response):
                    """Robustly extract and normalize sentiment from LLM response."""
                    if not raw_response:
                        return "ERROR"
                    
                    text = raw_response.strip().upper()
                    
                    # Direct matches
                    if text in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return text
                    
                    # Partial matches
                    if "POSITIVE" in text or "POS" in text:
                        return "POSITIVE"
                    if "NEGATIVE" in text or "NEG" in text:
                        return "NEGATIVE"
                    if "NEUTRAL" in text or "NEU" in text or text in ["NEUTRAL", "MIX", "MIXED", "NE"]:
                        return "NEUTRAL"
                    
                    # Fallback: first word
                    first_word = text.split()[0] if text.split() else ""
                    if first_word in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return first_word
                    
                    return "ERROR"
                
                results = []
                errors = 0
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, review in enumerate(sample_reviews):
                    status_text.text(f"Processing review {idx+1}/{sample_size}...")
                    progress_bar.progress((idx+1) / sample_size)
                    
                    try:
                        current_prompt = prompt_template.format(text=review)
                        response = query_dataset_groq(current_prompt, "", gr_key)
                        
                        # Robust sentiment parsing
                        sentiment = normalize_sentiment(response)
                        
                        results.append({
                            "Original Review": review[:50] + "..." if len(review) > 50 else review,
                            "Cleaned": review[:50] + "..." if len(review) > 50 else review,
                            "Sentiment": sentiment,
                            "API Response": response[:40] if response else "Empty"
                        })
                    
                    except Exception as e:
                        error_msg = str(e)
                        errors += 1
                        results.append({
                            "Original Review": review[:50] + "..." if len(review) > 50 else review,
                            "Cleaned": "N/A",
                            "Sentiment": "ERROR",
                            "API Response": str(e)[:40]
                        })
                
                progress_bar.empty()
                status_text.empty()
                
                if results:
                    # Display results table
                    st.markdown("### 📋 Classification Results (Groq API)")
                    df_results = pd.DataFrame(results)
                    
                    # Color code the results
                    def color_sentiment(val):
                        if val == "POSITIVE":
                            return "background-color: #d4edda; color: #155724;"
                        elif val == "NEGATIVE":
                            return "background-color: #f8d7da; color: #721c24;"
                        elif val == "NEUTRAL":
                            return "background-color: #fff3cd; color: #856404;"
                        else:
                            return "background-color: #e2e3e5; color: #383d41;"
                    
                    styled_df = df_results.style.applymap(color_sentiment, subset=['Sentiment'])
                    st.dataframe(styled_df, width='stretch', hide_index=True)
                    
                    # Show statistics
                    df_valid = df_results[(df_results['Sentiment'] != 'ERROR')]
                    
                    if len(df_valid) > 0:
                        st.markdown("### 📈 Statistics")
                        
                        positive_count = len(df_valid[df_valid['Sentiment'] == 'POSITIVE'])
                        negative_count = len(df_valid[df_valid['Sentiment'] == 'NEGATIVE'])
                        neutral_count = len(df_valid[df_valid['Sentiment'] == 'NEUTRAL'])
                        error_count = len(df_results[df_results['Sentiment'] == 'ERROR'])
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("😊 Positive", positive_count)
                        with col2:
                            st.metric("😞 Negative", negative_count)
                        with col3:
                            st.metric("😐 Neutral", neutral_count)
                        with col4:
                            st.metric("⚠️ Errors", error_count)
                        
                        # Chart
                        if len(df_valid) > 0:
                            sentiment_counts = df_valid['Sentiment'].value_counts()
                            if len(sentiment_counts) > 0:
                                st.markdown("### 📊 Distribution")
                                chart_data = pd.DataFrame({
                                    'Sentiment': sentiment_counts.index,
                                    'Count': sentiment_counts.values
                                })
                                st.bar_chart(chart_data.set_index('Sentiment'))
                    
                    if error_count > 0:
                        st.warning(f"⚠️ {error_count} classification(s) failed.")
        
        elif method_choice == "🌐 OpenRouter Mistral":
            # ==================== OPENROUTER MISTRAL METHOD ====================
            or_key = openrouter_api_key.strip() if openrouter_api_key else st.session_state.get("openrouter_key", "")
            
            if not or_key:
                st.error("❌ Please enter your OpenRouter API key first")
                st.markdown("""
                **How to get OpenRouter API Key:**
                1. Visit https://openrouter.ai
                2. Sign up with email
                3. Go to the dashboard
                4. Copy your API key
                5. Paste above and click the button
                """)
            else:
                from utils.openrouter import OpenRouterClient
                
                def normalize_sentiment_or(raw_response):
                    """Robustly extract sentiment from OpenRouter response."""
                    if not raw_response:
                        return "ERROR"
                    
                    text = raw_response.strip().upper()
                    
                    # Direct matches
                    if text in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return text
                    
                    # Partial matches
                    if "POSITIVE" in text or "POS" in text:
                        return "POSITIVE"
                    if "NEGATIVE" in text or "NEG" in text:
                        return "NEGATIVE"
                    if "NEUTRAL" in text or "NEU" in text or text in ["NEUTRAL", "MIX", "MIXED"]:
                        return "NEUTRAL"
                    
                    # Fallback: first word
                    first_word = text.split()[0] if text.split() else ""
                    if first_word in ["POSITIVE", "NEGATIVE", "NEUTRAL"]:
                        return first_word
                    
                    return "ERROR"
                
                try:
                    client = OpenRouterClient(or_key)
                    
                    results = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, review in enumerate(sample_reviews):
                        status_text.text(f"Processing review {idx+1}/{sample_size} with OpenRouter...")
                        progress_bar.progress((idx+1) / sample_size)
                        
                        try:
                            # Sanitize text
                            sanitized_review = sanitize_for_gemini(review)
                            
                            if not sanitized_review or len(sanitized_review.split()) < 2:
                                results.append({
                                    "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                    "Cleaned": "⚠️ Text too short",
                                    "Sentiment": "SKIP",
                                    "API Response": "Insufficient content"
                                })
                                continue
                            
                            # Build prompt from the template
                            or_prompt = prompt_template.format(text=sanitized_review)
                            
                            # Get response from OpenRouter (using Google Gemma - fastest free model)
                            response = client.generate_response(
                                or_prompt,
                                model="google/gemma-4-26b-a4b-it:free",
                                max_tokens=50,
                                temperature=0.05
                            )
                            
                            sentiment = normalize_sentiment_or(response)
                            
                            results.append({
                                "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                "Cleaned": sanitized_review[:50] + "..." if len(sanitized_review) > 50 else sanitized_review,
                                "Sentiment": sentiment,
                                "API Response": response[:40] if response else "Empty"
                            })
                        
                        except Exception as e:
                            error_msg = str(e)
                            if "invalid" in error_msg.lower() or "401" in error_msg or "unauthorized" in error_msg.lower():
                                st.error(f"❌ Invalid API Key - Please check your OpenRouter API key")
                                progress_bar.empty()
                                status_text.empty()
                                return
                            else:
                                results.append({
                                    "Original Review": review[:50] + "..." if len(review) > 50 else review,
                                    "Cleaned": "N/A",
                                    "Sentiment": "ERROR",
                                    "API Response": str(e)[:40]
                                })
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    if results:
                        st.markdown("### 📋 Classification Results (OpenRouter Mistral)")
                        df_results = pd.DataFrame(results)
                        
                        def color_sentiment(val):
                            if val == "POSITIVE":
                                return "background-color: #d4edda; color: #155724;"
                            elif val == "NEGATIVE":
                                return "background-color: #f8d7da; color: #721c24;"
                            elif val == "NEUTRAL":
                                return "background-color: #fff3cd; color: #856404;"
                            elif val == "SKIP":
                                return "background-color: #e7e8ea; color: #666; font-style: italic;"
                            else:
                                return "background-color: #e2e3e5; color: #383d41;"
                        
                        styled_df = df_results.style.applymap(color_sentiment, subset=['Sentiment'])
                        st.dataframe(styled_df, width='stretch', hide_index=True)
                        
                        # Show statistics
                        df_valid = df_results[(df_results['Sentiment'] != 'ERROR') & (df_results['Sentiment'] != 'SKIP')]
                        
                        if len(df_valid) > 0:
                            st.markdown("### 📈 Statistics")
                            
                            positive_count = len(df_valid[df_valid['Sentiment'] == 'POSITIVE'])
                            negative_count = len(df_valid[df_valid['Sentiment'] == 'NEGATIVE'])
                            neutral_count = len(df_valid[df_valid['Sentiment'] == 'NEUTRAL'])
                            error_count = len(df_results[df_results['Sentiment'] == 'ERROR'])
                            skip_count = len(df_results[df_results['Sentiment'] == 'SKIP'])
                            
                            col1, col2, col3, col4, col5 = st.columns(5)
                            with col1:
                                st.metric("😊 Positive", positive_count)
                            with col2:
                                st.metric("😞 Negative", negative_count)
                            with col3:
                                st.metric("😐 Neutral", neutral_count)
                            with col4:
                                st.metric("⏭️ Skipped", skip_count)
                            with col5:
                                st.metric("⚠️ Errors", error_count)
                            
                            # Chart
                            if len(df_valid) > 0:
                                sentiment_counts = df_valid['Sentiment'].value_counts()
                                if len(sentiment_counts) > 0:
                                    st.markdown("### 📊 Distribution")
                                    chart_data = pd.DataFrame({
                                        'Sentiment': sentiment_counts.index,
                                        'Count': sentiment_counts.values
                                    })
                                    st.bar_chart(chart_data.set_index('Sentiment'))
                        
                        st.success("✅ Classification complete! Used OpenRouter Mistral model.")
                        
                except Exception as e:
                    st.error(f"❌ OpenRouter Error: {str(e)}")
                    st.info("💡 Make sure: API key is valid, you have credits, internet connection is working")
    
    # ==================== SECTION 3: HUGGINGFACE BACKUP ====================
    st.markdown("")
    st.markdown("---")
    with st.container():
        st.markdown("""
        <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h2 style="color: white; margin: 0;">💡 SECTION 3: Local Testing (No API Key)</h2>
            <p style="color: rgba(255,255,255,0.8); margin: 5px 0 0 0;">Use HuggingFace for quick verification without API calls</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🤖 HuggingFace Zero-Shot Classification")
    if st.button("🏃 Test on 5 Reviews with HuggingFace", width='stretch'):
        with st.spinner("Loading HuggingFace model..."):
            try:
                from transformers import pipeline
                classifier = pipeline("zero-shot-classification")
                
                hf_results = []
                for idx, review in enumerate(sample_reviews[:5]):
                    try:
                        result = classifier(review, ["positive", "negative", "neutral"])
                        hf_results.append({
                            "Review": review[:70] + "..." if len(review) > 70 else review,
                            "Sentiment": result['labels'][0].upper(),
                            "Confidence": f"{result['scores'][0]:.1%}"
                        })
                    except:
                        hf_results.append({
                            "Review": review[:70] + "..." if len(review) > 70 else review,
                            "Sentiment": "ERROR",
                            "Confidence": "N/A"
                        })
                
                st.markdown("### 📋 HuggingFace Results")
                df_hf = pd.DataFrame(hf_results)
                st.dataframe(df_hf, width='stretch', hide_index=True)
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("💡 Install: `pip install transformers torch`")


def page_ai_chatbot():
    """11. Dataset-Aware AI Chatbot using Gemini or Groq API"""
    st.markdown("---")
    display_header("💬 Dataset-Aware AI Chatbot", "Intelligent assistant answering questions about airline customer feedback")
    
    # ==================== INITIALIZE SESSION STATE ====================
    if 'chat_messages' not in st.session_state:
        st.session_state.chat_messages = []
    
    # ==================== API PROVIDER SELECTION ====================
    provider_col1, provider_col2 = st.columns([2, 2])
    with provider_col1:
        chatbot_provider = st.radio(
            "📡 Select API Provider:",
            ["🤖 Gemini", "⚡ Groq"],
            horizontal=True,
            key="chatbot_provider"
        )
    
    # ==================== API KEY INPUT ====================
    with st.container():
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            if chatbot_provider == "🤖 Gemini":
                api_key_input = st.text_input(
                    "🔑 Google Gemini API Key:",
                    value=st.session_state.get("google_ai_key", ""),
                    type="password",
                    help="Get free key at https://aistudio.google.com/app/apikey",
                    label_visibility="collapsed"
                )
                if api_key_input:
                    st.session_state.google_ai_key = api_key_input
                current_api_key = api_key_input
            else:  # Groq
                api_key_input = st.text_input(
                    "🔑 Groq API Key:",
                    value=st.session_state.get("groq_api_key", ""),
                    type="password",
                    help="Get free key at https://console.groq.com/keys",
                    label_visibility="collapsed"
                )
                if api_key_input:
                    st.session_state.groq_api_key = api_key_input
                current_api_key = api_key_input
        with col2:
            st.info("💰 FREE\n20/day" if chatbot_provider == "🤖 Gemini" else "⚡ UNLIMITED")
        with col3:
            if st.button("🗑️ Clear Chat", width='stretch'):
                st.session_state.chat_messages = []
                st.success("Chat cleared!")
                st.rerun()
    
    # ==================== LOAD DATASET AND BUILD CONTEXT ====================
    @st.cache_data
    def build_dataset_context():
        """Build context from dataset"""
        df = load_dataset()
        df_processed = preprocess_dataset(df)
        
        # Get sentiment distribution
        if 'airline_sentiment' in df.columns:
            sentiment_counts = df['airline_sentiment'].value_counts().to_dict()
        else:
            sentiment_counts = {}
        
        # Get top positive and negative words
        all_text = ' '.join(df_processed['clean_text'].astype(str))
        word_freq = get_word_frequency(all_text, top_k=20)
        top_words = list(word_freq.keys())[:10]
        
        # Build context string
        context = f"""📊 AIRLINE SENTIMENT DATASET CONTEXT:

Dataset Overview:
- Total reviews: {len(df)}
- Positive: {sentiment_counts.get('positive', 0)}
- Negative: {sentiment_counts.get('negative', 0)}
- Neutral: {sentiment_counts.get('neutral', 0)}

Key Topics Mentioned:
- Top words: {', '.join(top_words[:10])}

Common Themes:
- Complaints often mention: delays, cancellations, poor service, lost baggage
- Positive feedback highlights: friendly staff, on-time flights, good customer service
- Customers frequently discuss: flight experience, booking process, airline operations

Dataset captures real airline customer feedback and sentiment patterns."""
        
        return context, df, sentiment_counts
    
    # Load context and dataset
    context, df, sentiment_counts = build_dataset_context()
    
    # ==================== DISPLAY DATASET STATS ====================
    st.markdown("### 📊 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📄 Total Reviews", f"{len(df):,}")
    with col2:
        st.metric("😊 Positive", sentiment_counts.get('positive', 0))
    with col3:
        st.metric("😞 Negative", sentiment_counts.get('negative', 0))
    with col4:
        st.metric("😐 Neutral", sentiment_counts.get('neutral', 0))
    
    # ==================== ERROR HANDLING ====================
    if not api_key_input:
        provider_name = "Google Gemini" if chatbot_provider == "🤖 Gemini" else "Groq"
        if chatbot_provider == "🤖 Gemini":
            st.warning("⚠️ **Please enter your Google Gemini API key to start chatting**\n\nGet a free key at https://aistudio.google.com/app/apikey (20 requests/day limit)")
        else:
            st.warning("⚠️ **Please enter your Groq API key to start chatting**\n\nGet a free key at https://console.groq.com/keys (unlimited requests)")
        return
    
    # ==================== DISPLAY CHAT HISTORY ====================
    st.markdown("---")
    st.markdown("### 💬 Conversation")
    
    # Display all previous messages
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    
    # ==================== EXAMPLE QUERIES / QUICK BUTTONS ====================
    st.markdown("### 💡 Quick Questions")
    col1, col2, col3, col4 = st.columns(4)
    
    example_queries = [
        ("🔴 Common Complaints", "What are the most common complaints in the dataset?"),
        ("💚 Positive Feedback", "What do customers like most about airlines?"),
        ("📊 Sentiment Trends", "Tell me about the sentiment distribution in the data."),
        ("✈️ Top Issues", "What are the top issues passengers face?"),
    ]
    
    cols = [col1, col2, col3, col4]
    for idx, (btn_label, query) in enumerate(example_queries):
        with cols[idx]:
            if st.button(btn_label, width='stretch', key=f"query_{idx}"):
                # Add user message to history
                st.session_state.chat_messages.append({
                    "role": "user",
                    "content": query
                })
                st.rerun()
    
    # ==================== CHAT INPUT ====================
    st.markdown("---")
    user_input = st.chat_input("Ask me anything about airline customer feedback...", key="chat_input")
    
    if user_input:
        # Add user message to chat history
        st.session_state.chat_messages.append({
            "role": "user",
            "content": user_input
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(user_input)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    # Build the full prompt with context
                    full_prompt = f"""You are an AI assistant analyzing airline customer feedback and sentiment.

{context}

User Question: {user_input}

Based ONLY on the dataset context provided above, answer the user's question. 
If the answer is not directly available in the context, infer logically from the patterns mentioned.
Provide structured, clear responses. Use bullet points when listing multiple items."""
                    
                    # Get response based on selected provider
                    if chatbot_provider == "🤖 Gemini":
                        from utils.google_ai import GoogleAIClient
                        client = GoogleAIClient(api_key_input.strip())
                        response = client.generate_response(full_prompt, max_tokens=500, temperature=0.7)
                    else:  # Groq
                        from utils.summarization_groq import query_dataset_groq
                        response = query_dataset_groq(user_input, context, api_key_input.strip())
                    
                    # Display response
                    st.write(response)
                    
                    # Add to chat history
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": response
                    })
                    
                except Exception as e:
                    error_msg = str(e)
                    st.error(f"❌ Error: {error_msg}")
                    
                    if chatbot_provider == "🤖 Gemini":
                        if "quota" in error_msg.lower() or "Daily Quota" in error_msg or "ResourceExhausted" in error_msg:
                            st.warning("💡 **Daily quota reached** (20 req/day). Try again tomorrow or use a new API key.")
                        elif "Invalid" in error_msg or "API key" in error_msg:
                            st.error("❌ Invalid API key. Get a fresh one at https://aistudio.google.com/app/apikey")
                    else:  # Groq
                        if "Invalid" in error_msg or "API key" in error_msg or "unauthorized" in error_msg.lower():
                            st.error("❌ Invalid Groq API key. Get a fresh one at https://console.groq.com/keys")
    
    # ==================== SIDEBAR OPTIONS ====================
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📚 Dataset Info")
        
        if st.button("📋 Show Dataset Context", width='stretch'):
            with st.expander("Dataset Statistics", expanded=True):
                st.code(context)
        
        if len(st.session_state.chat_messages) > 0:
            if st.button("💾 Export Chat History", width='stretch'):
                import json
                chat_export = json.dumps(st.session_state.chat_messages, indent=2)
                st.download_button(
                    label="Download Chat as JSON",
                    data=chat_export,
                    file_name="chat_history.json",
                    mime="application/json",
                    width='stretch'
                )
        
        st.markdown("---")
        st.markdown("### ❓ Help")
        st.markdown("""
        **How to use this chatbot:**
        
        1. Enter your Gemini API key (free tier: 20 req/day)
        2. Ask questions about airline customer feedback
        3. The chatbot understands:
           - Customer complaints
           - Positive feedback patterns
           - Sentiment distribution
           - Common issues in data
        
        **Example questions:**
        - "What are common complaints?"
        - "What do customers like most?"
        - "Which sentiment is most common?"
        - "What are top issues?"
        """)


# ==================== MAIN APP ====================

def main():
    """Main application"""
    
    # Top banner with branding
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0; text-align: center; font-size: 28px;">✈️ AirSense</h2>
        <p style="color: rgba(255,255,255,0.9); margin: 5px 0 0 0; text-align: center;">Intelligent NLP System for Airline Sentiment & Feedback Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h2 style="color: #667eea; margin: 0;">✈️ AirSense</h2>
        <p style="color: #666; font-size: 12px; margin: 5px 0 0 0;">Airline Sentiment Analysis</p>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**📂 Navigation**")
    
    pages = {
        "🏠 Home": page_overview,
        "📊 Dataset Explorer": page_dataset_explorer,
        "🧹 Text Preprocessing": page_text_preprocessing,
        "📈 EDA & Visualizations": page_eda_visualizations,
        "📂 Text Categorization": page_text_categorization,
        "😊 Sentiment Analysis": page_sentiment_analysis,
        "📄 Text Summarization": page_summarization,
        "🏷️ Named Entity Recognition": page_named_entity_recognition,
        "📊 Insights Dashboard": page_insights_dashboard,
        "🤖 Prompt Engineering": page_prompt_engineering,
        "💬 AI Chatbot": page_ai_chatbot
    }
    
    selected_page = st.sidebar.radio("Select a page:", list(pages.keys()), label_visibility="collapsed")
    
    # Sidebar info
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### 📱 About AirSense
    
    **Purpose:** Analyze airline customer feedback using advanced NLP techniques
    
    **Dataset:** Twitter Airline Sentiment (14,640 reviews)
    
    **Key Features:**
    - 🧹 Advanced text preprocessing
    - 😊 5-model sentiment analysis
    - 📝 Automatic text summarization
    - 🏷️ Entity recognition & extraction
    - 🤖 AI-powered insights
    - 💬 Dataset-aware chatbot
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    **Tech Stack:**
    - Streamlit
    - TensorFlow/Keras (LSTM)
    - Scikit-learn
    - Transformers (BERT)
    - Google Gemini API
    - LangChain
    """)
    st.sidebar.markdown("---")
    st.sidebar.caption("🚀 AirSense v1.0 | Made with ❤️ for airline sentiment analysis")
    
    # Initialize session state
    if 'df' not in st.session_state:
        st.session_state.df = load_dataset()
    
    if 'df_processed' not in st.session_state:
        st.session_state.df_processed = preprocess_dataset(st.session_state.df)
    
    # Display selected page
    pages[selected_page]()


if __name__ == "__main__":
    main()
