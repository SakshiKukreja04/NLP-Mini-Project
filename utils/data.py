"""
Data Loading and Utilities Module
Handles dataset loading and processing
"""

import os
import pandas as pd
import numpy as np
import streamlit as st


def load_kaggle_dataset(dataset_name="crowdflower/twitter-airline-sentiment"):
    """
    Load dataset from Kaggle using kagglehub
    
    Args:
        dataset_name (str): Kaggle dataset identifier
    
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        import kagglehub
        path = kagglehub.dataset_download(dataset_name)
        
        # Find CSV files in the path
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        
        if not csv_files:
            raise FileNotFoundError("No CSV files found in dataset")
        
        # Load the main CSV (usually Tweets.csv)
        if 'Tweets.csv' in csv_files:
            csv_file = 'Tweets.csv'
        else:
            csv_file = csv_files[0]
        
        file_path = os.path.join(path, csv_file)
        df = pd.read_csv(file_path)
        return df
    
    except Exception as e:
        print(f"Error loading from Kaggle: {e}")
        return None


def load_local_dataset(file_path):
    """
    Load dataset from local CSV file
    
    Args:
        file_path (str): Path to CSV file
    
    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading local file: {e}")
        return None


def validate_dataset(df):
    """
    Validate dataset structure and content
    
    Args:
        df (pd.DataFrame): Input dataset
    
    Returns:
        dict: Validation results
    """
    results = {
        'is_valid': True,
        'issues': [],
        'stats': {}
    }
    
    # Check basic structure
    if df is None or len(df) == 0:
        results['is_valid'] = False
        results['issues'].append("Dataset is empty")
        return results
    
    # Check required columns
    required_columns = ['text']
    for col in required_columns:
        if col not in df.columns:
            results['is_valid'] = False
            results['issues'].append(f"Missing required column: {col}")
    
    # Check for duplicates
    if df.duplicated().sum() > 0:
        results['issues'].append(f"Found {df.duplicated().sum()} duplicate rows")
    
    # Check for missing values
    missing = df.isnull().sum()
    for col, count in missing[missing > 0].items():
        results['issues'].append(f"Column '{col}' has {count} missing values")
    
    # Add statistics
    results['stats'] = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
        'duplicate_rows': df.duplicated().sum()
    }
    
    return results


def get_dataset_summary(df):
    """
    Get comprehensive summary of dataset
    
    Args:
        df (pd.DataFrame): Input dataset
    
    Returns:
        dict: Summary statistics
    """
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
    }
    
    return summary


def sample_stratified(df, target_column, frac=0.1, random_state=42):
    """
    Get stratified sample of dataset
    
    Args:
        df (pd.DataFrame): Input dataset
        target_column (str): Column for stratification
        frac (float): Fraction of data to sample
        random_state (int): Random seed
    
    Returns:
        pd.DataFrame: Sampled dataset
    """
    if target_column not in df.columns:
        return df.sample(frac=frac, random_state=random_state)
    
    return df.groupby(target_column, group_keys=False).apply(
        lambda x: x.sample(frac=frac, random_state=random_state)
    )


def clean_dataset(df, remove_duplicates=True, drop_na_columns=None):
    """
    Clean dataset
    
    Args:
        df (pd.DataFrame): Input dataset
        remove_duplicates (bool): Remove duplicate rows
        drop_na_columns (list): Columns to drop if any NA
    
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    df_clean = df.copy()
    
    # Remove duplicates
    if remove_duplicates:
        df_clean = df_clean.drop_duplicates()
    
    # Drop rows with NA in specified columns
    if drop_na_columns:
        df_clean = df_clean.dropna(subset=drop_na_columns)
    
    return df_clean


def get_dataset_info_html(df):
    """
    Generate HTML summary of dataset
    
    Args:
        df (pd.DataFrame): Input dataset
    
    Returns:
        str: HTML string
    """
    info = f"""
    <div style="background-color: #f0f2f6; padding: 15px; border-radius: 5px;">
        <h3>📊 Dataset Summary</h3>
        <ul style="list-style: none; padding: 0;">
            <li><b>Rows:</b> {len(df):,}</li>
            <li><b>Columns:</b> {len(df.columns)}</li>
            <li><b>Memory:</b> {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB</li>
            <li><b>Duplicates:</b> {df.duplicated().sum()}</li>
            <li><b>Missing Values:</b> {df.isnull().sum().sum()}</li>
        </ul>
    </div>
    """
    return info


def export_dataset(df, format='csv', filepath=None):
    """
    Export dataset to file
    
    Args:
        df (pd.DataFrame): Dataset to export
        format (str): Export format ('csv', 'excel', 'json')
        filepath (str): Output file path
    
    Returns:
        bool: Success status
    """
    try:
        if format == 'csv':
            df.to_csv(filepath, index=False)
        elif format == 'excel':
            df.to_excel(filepath, index=False)
        elif format == 'json':
            df.to_json(filepath, orient='records')
        else:
            return False
        
        return True
    except Exception as e:
        print(f"Error exporting: {e}")
        return False


def get_column_statistics(df, column):
    """
    Get detailed statistics for a column
    
    Args:
        df (pd.DataFrame): Input dataset
        column (str): Column name
    
    Returns:
        dict: Statistics
    """
    col_data = df[column]
    
    if col_data.dtype == 'object':
        stats = {
            'type': 'categorical',
            'unique': col_data.nunique(),
            'mode': col_data.mode()[0] if not col_data.mode().empty else None,
            'missing': col_data.isnull().sum(),
            'value_counts': col_data.value_counts().head(10).to_dict()
        }
    else:
        stats = {
            'type': 'numeric',
            'mean': col_data.mean(),
            'median': col_data.median(),
            'std': col_data.std(),
            'min': col_data.min(),
            'max': col_data.max(),
            'missing': col_data.isnull().sum()
        }
    
    return stats
