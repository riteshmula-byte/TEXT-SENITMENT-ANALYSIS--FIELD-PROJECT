import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from transformers import pipeline
import time
import re
from typing import Tuple, Optional
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# --- Configuration & Constants ---

SENTIMENT_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SUMMARIZATION_MODEL_ID = "sshleifer/distilbart-cnn-12-6" 
SENTIMENT_MAP = {"NEGATIVE": -1, "NEUTRAL": 0, "POSITIVE": 1}
COLOR_MAP = {'NEGATIVE': '#ff6b6b', 'NEUTRAL': '#4ecdc4', 'POSITIVE': '#45b7d1'}
EMOJI_MAP = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "🟡"}

DEFAULT_TEXT = """The new electric vehicle model launched last week promised revolutionary battery life and speed. Initial customer reviews, however, have been strikingly mixed. While the acceleration is undeniably exhilarating, the software interface is a complete nightmare. Navigation consistently lags, and frequent system crashes make the central touchscreen unusable. They need to address the poor user experience immediately, despite the excellent hardware engineering."""

# --- Page Setup and Styling ---

st.set_page_config(
    page_title="Text Analysis Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme 
def apply_custom_css():
    """Applies the custom CSS for the dark theme and styling."""
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        div[data-testid="stAppViewContainer"] { background-color: #000000; font-family: 'Inter', sans-serif; color: #ffffff; }
        div[data-testid="stHeader"] { background-color: #000000; }
        div[data-testid="stSidebar"] { background-color: #111111; border-right: 1px solid #333333; }
        h1, h2, h3 { color: #ffffff !important; font-weight: 600; }
        .main-title { text-align: center; font-size: 2.8rem; font-weight: 700; margin-bottom: 2rem; background: linear-gradient(135deg, #45b7d1, #667eea); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .subtitle { color: #cccccc; text-align: center; font-size: 1.1rem; margin-bottom: 2rem; }
        .stButton > button { background: linear-gradient(135deg, #45b7d1, #667eea); color: #ffffff; border: none; padding: 10px 20px; border-radius: 8px; font-weight: 600; transition: all 0.3s ease; }
        .stButton > button:hover { background: linear-gradient(135deg, #667eea, #45b7d1); transform: translateY(-2px); box-shadow: 0 4px 12px rgba(69,183,209,0.3); }
        .stTextInput input, .stTextArea textarea, .stSelectbox div, .stSlider div { background-color: #1a1a1a !important; color: #ffffff !important; border: 1px solid #333333 !important; border-radius: 8px !important; }
        label { color: #ffffff !important; font-weight: 500 !important; }
        [data-testid="stMetric"] { background: linear-gradient(145deg, #1a1a1a, #2a2a2a); border: 1px solid #333333; border-radius: 12px; padding: 16px; color: #ffffff; }
        .info-box { padding: 15px; border-radius: 10px; border-left: 5px solid #4ecdc4; background-color: #1a1a1a; box-shadow: 0 4px 6px rgba(0,0,0,0.2); }
        </style>
    """, unsafe_allow_html=True)

apply_custom_css()

# --- LLM and Sentiment Analyzer Initialization ---

@st.cache_resource(show_spinner="Loading Sentiment Model...")
def load_sentiment_analyzer():
    """Loads the RoBERTa sentiment pipeline, cached for efficiency."""
    try:
        return pipeline("sentiment-analysis", model=SENTIMENT_MODEL_ID, truncation=True)
    except Exception as e:
        st.error(f"Failed to load sentiment analyzer: {e}")
        return None

@st.cache_resource(show_spinner="Loading Abstractive Summarization Model (DistilBART-CNN)...")
def load_summarization_pipeline():
    """Loads the DistilBART-CNN summarization pipeline, cached for efficiency."""
    try:
        return pipeline("summarization", model=SUMMARIZATION_MODEL_ID, tokenizer=SUMMARIZATION_MODEL_ID, truncation=True)
    except Exception as e:
        st.error(f"Failed to load summarization model: {e}")
        return None

sentiment_analyzer = load_sentiment_analyzer()
summarizer_pipeline = load_summarization_pipeline() 

# --- Core Function: Keyword Extraction ---

def extract_keywords(text: str, top_n: int = 10) -> list:
    """Extract top keywords using TF-IDF."""
    try:
        # Common English stop words
        stop_words = set([
            'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", 
            "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 
            'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 
            'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 
            'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 
            'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 
            'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
            'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 
            'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 
            'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 
            'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'both', 'each', 
            'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 
            'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 
            'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 
            'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', 
            "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 
            'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', 
            "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', 
            "won't", 'wouldn', "wouldn't"
        ])
        
        vectorizer = TfidfVectorizer(
            max_features=top_n * 3,
            stop_words=list(stop_words),
            ngram_range=(1, 2),
            min_df=1
        )
        
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        
        # Get TF-IDF scores
        tfidf_scores = tfidf_matrix.toarray()[0]
        
        # Sort and get top keywords
        top_indices = np.argsort(tfidf_scores)[::-1][:top_n]
        keywords = [(feature_names[i], tfidf_scores[i]) for i in top_indices if tfidf_scores[i] > 0]
        
        return keywords
    except Exception as e:
        st.error(f"Error extracting keywords: {e}")
        return []

# --- Core Function: LLM Abstractive Summarization (DistilBART-CNN) ---

def get_abstractive_summary(text: str, max_length: int) -> str:
    """Generates an abstractive summary using the fast DistilBART-CNN model."""
    global summarizer_pipeline 
    if not summarizer_pipeline:
        return "Abstractive model not loaded."
    
    try:
        summary = summarizer_pipeline(
            text, 
            max_length=max_length, 
            min_length=15, 
            do_sample=False, 
            num_beams=4 
        )
        return summary[0]['summary_text']
    except Exception as e:
        if "sequence length" in str(e).lower():
             return "Error: Input text is too long for the model's maximum context length. Please shorten the text."
        return f"Error during abstractive summarization: {e}"

# --- Core Function: Sentiment Analysis ---

def _normalize_sentiment_label(label: str) -> str:
    """Normalize sentiment labels to consistent format (POSITIVE, NEUTRAL, NEGATIVE)."""
    label = str(label).upper()
    if 'NEGATIVE' in label or 'NEG' in label or label == 'LABEL_0':
        return 'NEGATIVE'
    elif 'POSITIVE' in label or 'POS' in label or label == 'LABEL_2':
        return 'POSITIVE'
    else:
        return 'NEUTRAL'

def analyze_sentiment(text: str, full_analysis: bool) -> Tuple[Optional[pd.DataFrame], Optional[float]]:
    """Analyzes sentiment either sentence-by-sentence or as a single block."""
    global sentiment_analyzer
    if not sentiment_analyzer:
        return None, None

    # Split text based on analysis mode
    segments = [text] if full_analysis else [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    segments_to_analyze = [s for s in segments if s.strip()]
    
    if not segments_to_analyze:
        return None, None
    
    try:
        sentiment_results = sentiment_analyzer(segments_to_analyze, batch_size=4)
    except Exception as e:
        st.error(f"Error during sentiment pipeline execution: {e}")
        return None, None

    results = []
    for sentence, result in zip(segments_to_analyze, sentiment_results):
        if isinstance(result, dict) and 'label' in result and 'score' in result:
            label = _normalize_sentiment_label(result['label'])
            results.append({
                'Text': sentence,
                'Sentiment': label,
                'Score': result['score']
            })
        else:
            results.append({'Text': sentence, 'Sentiment': 'NEUTRAL', 'Score': 0.0})

    df = pd.DataFrame(results)
    if df.empty:
        return None, None

    # Calculate overall score
    df["SentimentValue"] = df["Sentiment"].map(SENTIMENT_MAP).fillna(0)
    overall_score = df["SentimentValue"].mean()
    
    return df, overall_score

# --- Display Functions (Modularized Output) ---

def display_abstractive_results(abstractive_summary: str, keywords: list):
    """Displays the abstractive summary and keywords."""
    st.markdown("### 🧠 Abstractive Summary (DistilBART-CNN)") 
    st.markdown(f'<div class="info-box"><p style="color: #ffffff;">{abstractive_summary}</p></div>', unsafe_allow_html=True)
    
    # Display Keywords
    if keywords:
        st.markdown("### 🔑 Top Keywords (TF-IDF)")
        
        # Create columns for keywords display (5 keywords per row)
        num_cols = 5
        rows_needed = (len(keywords) + num_cols - 1) // num_cols
        
        for row in range(rows_needed):
            cols = st.columns(num_cols)
            for col_idx in range(num_cols):
                keyword_idx = row * num_cols + col_idx
                if keyword_idx < len(keywords):
                    keyword, score = keywords[keyword_idx]
                    with cols[col_idx]:
                        # Create a styled container for each keyword
                        st.markdown(f"""
                            <div style="background: linear-gradient(135deg, #667eea, #45b7d1); 
                                        padding: 10px; border-radius: 12px; 
                                        text-align: center; margin-bottom: 8px;
                                        box-shadow: 0 2px 4px rgba(0,0,0,0.3);">
                                <div style="color: white; font-weight: 600; font-size: 0.9em;">
                                    {keyword}
                                </div>
                                <div style="color: rgba(255,255,255,0.8); font-size: 0.75em; margin-top: 4px;">
                                    {score:.3f}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
    
    st.markdown("---")

def get_overall_mood(overall_score: float) -> str:
    """Determines a friendly overall mood based on the score."""
    if overall_score > 0.1: 
        return "😊 Mostly Positive"
    elif overall_score < -0.1: 
        return "😞 Mostly Negative"
    else: 
        return "😐 Balanced/Neutral"

def display_sentiment_metrics(df_custom: pd.DataFrame, overall_score: float):
    """Displays key sentiment metrics using st.metric."""
    st.markdown("### 📊 Sentiment Metrics")
    mood = get_overall_mood(overall_score)
    
    col1, col2, col3 = st.columns(3)
    
    with col1: 
        st.metric(
            label="Overall Sentiment Score", 
            value=f"{overall_score:.3f}", 
            help="Scale: -1 (Very Negative) to +1 (Very Positive)"
        )
    
    with col2: 
        st.metric(label="Overall Mood", value=mood)
    
    with col3:
        st.metric(label="Segments Analyzed", value=len(df_custom))

# --- Plotting Functions ---

def create_pie_chart(sentiment_counts: pd.Series) -> go.Figure:
    """Create a modern styled pie chart for sentiment distribution."""
    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=sentiment_counts.index, 
        values=sentiment_counts.values, 
        hole=0.4,
        marker=dict(
            colors=[COLOR_MAP.get(label, '#95a5a6') for label in sentiment_counts.index], 
            line=dict(color='#333333', width=2)
        ),
        textfont=dict(size=14, color='white'), 
        textinfo='label+percent', 
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
    ))
    fig.update_layout(
        title={'text': 'Sentiment Distribution', 'x': 0.5, 'xanchor': 'center', 'font': {'size': 18, 'color': '#ffffff'}},
        paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a', font={'color': '#ffffff', 'family': 'Inter'}, 
        showlegend=True, height=400,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5, font=dict(color='white'))
    )
    return fig

def create_bar_chart(sentiment_counts: pd.Series) -> go.Figure:
    """Create an interactive bar chart for sentiment count distribution."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sentiment_counts.index, 
        y=sentiment_counts.values,
        marker_color=[COLOR_MAP.get(sentiment, '#95a5a6') for sentiment in sentiment_counts.index],
        marker=dict(line=dict(color='#333333', width=2)),
        hovertemplate='<b>%{x}</b><br>Count: %{y}<br><extra></extra>', 
        text=sentiment_counts.values, 
        textposition='outside',
        textfont=dict(color='white', size=14, family='Inter')
    ))
    fig.update_layout(
        title={'text': 'Sentiment Count Distribution', 'x': 0.5, 'xanchor': 'center', 'font': {'size': 18, 'color': '#ffffff'}},
        xaxis=dict(title='Sentiment Category', color='#ffffff', gridcolor='#333333'),
        yaxis=dict(title='Count', color='#ffffff', gridcolor='#333333'),
        paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a', font={'color': '#ffffff', 'family': 'Inter'}, 
        showlegend=False, height=400
    )
    return fig

def display_charts_and_details(df_custom: pd.DataFrame, sentence_analysis: bool):
    """Displays the distribution charts and the detailed breakdown table."""
    
    if len(df_custom) > 1:
        st.markdown("### 📈 Sentiment Distribution")
        sentiment_counts = df_custom["Sentiment"].value_counts()
        
        col_pie, col_bar = st.columns(2)
        
        with col_pie:
            st.plotly_chart(create_pie_chart(sentiment_counts), use_container_width=True)
        
        with col_bar:
            st.plotly_chart(create_bar_chart(sentiment_counts), use_container_width=True)
        
        if sentence_analysis:
            st.markdown("### 📝 Segment-by-Segment Breakdown")
            df_custom["Sentiment_Display"] = df_custom["Sentiment"] + " " + df_custom["Sentiment"].map(EMOJI_MAP)
            df_custom["Confidence"] = (df_custom["Score"] * 100).round(1).astype(str) + "%"
            
            display_df = df_custom[["Text", "Sentiment_Display", "Confidence"]].copy()
            display_df.columns = ["Text Segment", "Sentiment", "Confidence"]
            st.dataframe(display_df, use_container_width=True, height=400)
    else:
        st.markdown("### 📝 Single Text Analysis Result")
        sentiment = df_custom.iloc[0]['Sentiment']
        confidence = df_custom.iloc[0]['Score']
        sentiment_color = COLOR_MAP.get(sentiment, "#95a5a6")
        
        st.markdown(f"""
            <div style="padding: 20px; border-radius: 12px; border-left: 4px solid {sentiment_color}; 
                        background: linear-gradient(145deg, #1a1a1a, #2a2a2a); border: 1px solid #333333; margin: 16px 0;">
                <h4 style="color: {sentiment_color}; margin-top: 0;">
                    Overall Sentiment: {sentiment}
                </h4>
                <p style="margin-bottom: 0; color: #ffffff;">
                    <strong>Confidence:</strong> {confidence:.1%}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
# --- Sidebar Configuration ---

with st.sidebar:
    st.title("⚙️ Settings")
    
    st.subheader("📝 Sentiment Analysis Mode")
    sentence_analysis_mode = st.checkbox(
        "Granular (Sentence-by-Sentence) Analysis", 
        value=True,
        help="Analyze each sentence separately for granular sentiment insights. If unchecked, the entire text is analyzed as one unit."
    )
    
    st.markdown("---")
    st.subheader("🧠 Abstractive Summary")
    
    st.success("✅ DistilBART-CNN Summary is enabled and optimized for speed.")
    
    abstractive_max_length = st.slider("Summary Max Length", min_value=50, max_value=200, value=130, step=10)
    
    st.markdown("---")
    st.subheader("🔑 Keyword Extraction")
    num_keywords = st.slider("Number of Keywords to Extract", min_value=5, max_value=20, value=10, step=1)


# --- Main App Body ---

st.markdown('<div class="main-title">Text Senitment Analysis and summarizer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyze sentiment (RoBERTa) and summarize text using the fast <strong>DistilBART-CNN</strong> model</div>', unsafe_allow_html=True)

st.markdown("### Enter Your Text for Analysis")

custom_text = st.text_area(
    "Paste or type your text here:",
    height=250,
    value=DEFAULT_TEXT,
    placeholder="Enter a review, an article, a comment section, or any text you wish to analyze...",
    help="The analysis speed has been significantly improved using the DistilBART model."
)

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    analyze_text_button = st.button("🚀 Analyze Text (Fast Mode)", use_container_width=True)

# --- Analysis Execution ---

if analyze_text_button and custom_text:
    
    if not sentiment_analyzer:
        st.error("Sentiment analyzer is not available. Cannot proceed.")
        st.stop()
        
    with st.status("Performing Analysis...", expanded=True) as status:

        # 1. Sentiment Analysis
        status.update(label="1. Performing Sentiment Analysis (RoBERTa)...")
        df_custom, overall_score = analyze_sentiment(custom_text, full_analysis=not sentence_analysis_mode)
        time.sleep(0.2) 

        if df_custom is None or overall_score is None:
            status.update(label="Analysis failed! Invalid text.", state="error", expanded=False)
            st.stop()
        
        # 2. Abstractive Analysis (DistilBART-CNN)
        if summarizer_pipeline:
            status.update(label="2. Generating Abstractive Summary (DistilBART-CNN)...")
            abstractive_summary = get_abstractive_summary(custom_text, max_length=abstractive_max_length)
            time.sleep(0.2) 
        else:
            abstractive_summary = "DistilBART-CNN model failed to load. Summary unavailable."
        
        # 3. Keyword Extraction
        status.update(label="3. Extracting Keywords (TF-IDF)...")
        keywords = extract_keywords(custom_text, top_n=num_keywords)
        time.sleep(0.2)
        
        status.update(label="✅ Analysis completed successfully!", state="complete", expanded=False)

    # --- Display Results ---
    
    # Abstractive Summary and Keywords Result
    display_abstractive_results(abstractive_summary, keywords)
    
    # Sentiment Metrics
    display_sentiment_metrics(df_custom, overall_score)

    # Charts and Detail Table
    display_charts_and_details(df_custom, sentence_analysis_mode)
    
    # --- Download Option ---
    st.markdown("---")
    st.markdown("### 📥 Export Results")
    csv_custom = df_custom.drop(columns=['SentimentValue'], errors='ignore').to_csv(index=False)
    st.download_button(
        label="Download Segment Analysis as CSV",
        data=csv_custom,
        file_name=f"text_analysis_{time.strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
    
    # --- Footer ---
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #777777;'>"
        "Sentiment powered by RoBERTa. Abstractive Summary by <strong>DistilBART-CNN</strong> (Optimized for speed).</p>", 
        unsafe_allow_html=True
    )

elif analyze_text_button and not custom_text:
    st.warning("⚠️ Please enter some text to analyze.")