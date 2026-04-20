"""
Named Entity Recognition (NER) Module
Uses spaCy for entity extraction
"""

import spacy
import pandas as pd

# Try loading spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
    HAS_SPACY = True
except OSError:
    HAS_SPACY = False
    nlp = None


def load_spacy_model():
    """Load spaCy model if not already loaded"""
    global nlp, HAS_SPACY
    if not HAS_SPACY:
        try:
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], 
                         capture_output=True)
            nlp = spacy.load("en_core_web_sm")
            HAS_SPACY = True
        except:
            HAS_SPACY = False
    return nlp


def extract_entities(text):
    """
    Extract named entities from text
    
    Args:
        text (str): Input text
    
    Returns:
        list: List of entities with their labels
    """
    if not HAS_SPACY:
        load_spacy_model()
    
    if not HAS_SPACY:
        return []
    
    doc = nlp(text)
    entities = []
    
    for ent in doc.ents:
        entities.append({
            'text': ent.text,
            'label': ent.label_,
            'start': ent.start_char,
            'end': ent.end_char
        })
    
    return entities


def extract_entities_batch(texts):
    """
    Extract entities from multiple texts
    
    Args:
        texts (list): List of texts
    
    Returns:
        pd.DataFrame: Entities with source text
    """
    if not HAS_SPACY:
        load_spacy_model()
    
    all_entities = []
    
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            all_entities.append({
                'text': text,
                'entity': ent.text,
                'label': ent.label_
            })
    
    return pd.DataFrame(all_entities)


def highlight_entities_html(text):
    """
    Create HTML with highlighted entities
    
    Args:
        text (str): Input text
    
    Returns:
        str: HTML string
    """
    if not HAS_SPACY:
        load_spacy_model()
    
    if not HAS_SPACY:
        return text
    
    doc = nlp(text)
    
    # Color mapping for entity labels
    label_colors = {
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
    
    html = "<div style='line-height: 2.5; text-align: left;'>"
    last_end = 0
    
    for ent in doc.ents:
        # Add text before entity
        html += text[last_end:ent.start_char]
        
        # Add highlighted entity
        color = label_colors.get(ent.label_, '#b2bec3')
        html += f"<span style='background-color: {color}; padding: 3px 5px; border-radius: 3px; margin: 0 2px;'>"
        html += f"<b>{ent.text}</b> ({ent.label_})</span>"
        
        last_end = ent.end_char
    
    # Add remaining text
    html += text[last_end:]
    html += "</div>"
    
    return html


def get_entity_statistics(texts):
    """
    Get statistics about entities in texts
    
    Args:
        texts (list): List of texts
    
    Returns:
        dict: Entity statistics
    """
    if not HAS_SPACY:
        load_spacy_model()
    
    entity_counts = {}
    
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            label = ent.label_
            entity_counts[label] = entity_counts.get(label, 0) + 1
    
    return entity_counts


def get_key_entities(texts, entity_type='PERSON', top_k=10):
    """
    Get top entities of a specific type
    
    Args:
        texts (list): List of texts
        entity_type (str): Entity type filter
        top_k (int): Number of top entities
    
    Returns:
        dict: Top entities
    """
    if not HAS_SPACY:
        load_spacy_model()
    
    entity_freq = {}
    
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ == entity_type:
                entity_freq[ent.text] = entity_freq.get(ent.text, 0) + 1
    
    # Sort and get top K
    sorted_entities = sorted(entity_freq.items(), key=lambda x: x[1], reverse=True)
    return dict(sorted_entities[:top_k])
