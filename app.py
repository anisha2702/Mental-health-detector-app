import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="Mental Health Sentiment Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: none;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: translateY(-2px);
        transition: all 0.3s;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD MODEL AND RESOURCES
# ============================================================================

@st.cache_resource
def load_model_and_resources():
    """Load trained model, vectorizer, and metadata"""
    try:
        # Load model
        with open('models/baseline_logistic_regression.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load vectorizer
        with open('models/tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        # Load label mappings
        with open('data/processed/label_mapping.json', 'r') as f:
            label_mappings = json.load(f)
        
        # Load metadata
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        idx_to_label = {int(k): v for k, v in label_mappings['idx_to_label'].items()}
        
        return model, vectorizer, idx_to_label, metadata, None
    
    except Exception as e:
        return None, None, None, None, str(e)

# Load resources
model, vectorizer, idx_to_label, metadata, error = load_model_and_resources()

# ============================================================================
# PREDICTION FUNCTION
# ============================================================================

def predict_sentiment(text, model, vectorizer, idx_to_label):
    """
    Predict mental health sentiment for input text
    
    Parameters:
    -----------
    text : str
        Input text
    model : sklearn model
        Trained classifier
    vectorizer : TfidfVectorizer
        Fitted vectorizer
    idx_to_label : dict
        Label index to name mapping
    
    Returns:
    --------
    dict : Prediction results
    """
    # Vectorize text
    text_vectorized = vectorizer.transform([text])
    
    # Get prediction
    prediction = model.predict(text_vectorized)[0]
    predicted_label = idx_to_label[prediction]
    
    # Get probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(text_vectorized)[0]
    else:
        # For SVM
        decision = model.decision_function(text_vectorized)[0]
        exp_decision = np.exp(decision - np.max(decision))
        probabilities = exp_decision / exp_decision.sum()
    
    # Create probability dictionary
    prob_dict = {idx_to_label[i]: float(prob) for i, prob in enumerate(probabilities)}
    
    # Sort by probability
    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    
    return {
        'predicted_label': predicted_label,
        'confidence': prob_dict[predicted_label],
        'all_probabilities': prob_dict,
        'sorted_probabilities': sorted_probs
    }

# ============================================================================
# COLOR MAPPING FOR CATEGORIES
# ============================================================================

CATEGORY_COLORS = {
    'Normal': '#28a745',
    'Depression': '#dc3545',
    'Anxiety': '#ffc107',
    'Stress': '#fd7e14',
    'Suicidal': '#6f42c1',
    'Bipolar': '#e83e8c',
    'Personality disorder': '#17a2b8',
    'Personality Disorder': '#17a2b8'
}

CATEGORY_EMOJIS = {
    'Normal': '😊',
    'Depression': '😢',
    'Anxiety': '😰',
    'Stress': '😓',
    'Suicidal': '🆘',
    'Bipolar': '🎭',
    'Personality disorder': '🧩',
    'Personality Disorder': '🧩'
}

# ============================================================================
# HEADER
# ============================================================================

st.markdown('<h1 class="main-header">🧠 Mental Health Sentiment Detector</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Powered Mental Health State Analysis from Text</p>', unsafe_allow_html=True)

# Check if model loaded successfully
if error:
    st.error(f"⚠️ Error loading model: {error}")
    st.info("""
    **Setup Instructions:**
    1. Make sure you've trained the model (run Notebook 03)
    2. Check that these files exist:
       - `models/baseline_logistic_regression.pkl`
       - `models/tfidf_vectorizer.pkl`
       - `data/processed/label_mapping.json`
       - `models/model_metadata.json`
    3. Run this app from the project root directory
    """)
    st.stop()

# ============================================================================
# SIDEBAR - MODEL INFO AND SETTINGS
# ============================================================================

with st.sidebar:
    st.header("📊 Model Information")
    
    if metadata:
        st.metric("Model Type", metadata.get('model_name', 'N/A'))
        st.metric("Validation Accuracy", f"{metadata.get('validation_accuracy', 0)*100:.2f}%")
        st.metric("Validation F1-Score", f"{metadata.get('validation_f1', 0)*100:.2f}%")
        st.metric("Number of Classes", metadata.get('num_classes', 0))
        st.metric("Training Samples", f"{metadata.get('training_samples', 0):,}")
    
    st.markdown("---")
    
    st.header("⚙️ Settings")
    show_probabilities = st.checkbox("Show All Probabilities", value=True)
    show_visualization = st.checkbox("Show Visualization", value=True)
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    
    st.markdown("---")
    
    st.header("ℹ️ About")
    st.info("""
    This app uses machine learning to analyze text and detect potential mental health states.
    
    **Categories:**
    - Normal
    - Depression
    - Anxiety
    - Stress
    - Suicidal
    - Bipolar
    - Personality Disorder
    
    **Note:** This is for informational purposes only and should not replace professional medical advice.
    """)

# ============================================================================
# MAIN CONTENT
# ============================================================================

# Important disclaimer
st.markdown("""
<div class="warning-box">
    <strong>⚠️ Important Disclaimer:</strong><br>
    This tool is for educational and informational purposes only. It should NOT be used as a substitute for professional 
    mental health diagnosis or treatment. If you or someone you know is experiencing mental health issues, please 
    consult with a qualified healthcare professional.
    
    <br><br>
    <strong>Crisis Resources:</strong><br>
    • National Suicide Prevention Lifeline: 988<br>
    • Crisis Text Line: Text "HELLO" to 741741<br>
    • International Association for Suicide Prevention: https://www.iasp.info/resources/Crisis_Centres/
</div>
""", unsafe_allow_html=True)

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Single Prediction", "📊 Batch Analysis", "📈 Analytics", "🧪 Examples"])

# ============================================================================
# TAB 1: SINGLE PREDICTION
# ============================================================================

with tab1:
    st.header("Analyze Your Text")
    
    # Text input
    user_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Example: I've been feeling really anxious lately and can't stop worrying about everything...",
        help="Enter any text and we'll analyze the mental health sentiment"
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        analyze_button = st.button("🔍 Analyze Text", type="primary", use_container_width=True)
    
    if analyze_button and user_input.strip():
        with st.spinner("Analyzing text..."):
            # Add a small delay for better UX
            time.sleep(0.5)
            
            # Get prediction
            result = predict_sentiment(user_input, model, vectorizer, idx_to_label)
            
            # Display results
            st.markdown("---")
            st.subheader("📋 Analysis Results")
            
            # Main prediction with confidence
            predicted_label = result['predicted_label']
            confidence = result['confidence']
            emoji = CATEGORY_EMOJIS.get(predicted_label, '🔍')
            color = CATEGORY_COLORS.get(predicted_label, '#666')
            
            # Check confidence threshold
            if confidence < confidence_threshold:
                st.warning(f"⚠️ Low confidence prediction ({confidence*100:.1f}%). Results may be uncertain.")
            
            # Display main result
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class="prediction-box" style="background-color: {color}20; border-left: 5px solid {color};">
                    <h2 style="color: {color}; margin: 0;">{emoji} {predicted_label}</h2>
                    <p style="font-size: 1.2rem; color: #666; margin: 0.5rem 0 0 0;">
                        Confidence: <strong>{confidence*100:.2f}%</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence * 100,
                    title={'text': "Confidence Score"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': color},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 75], 'color': "#90EE90"},
                            {'range': [75, 100], 'color': "#32CD32"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': confidence_threshold * 100
                        }
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig, use_container_width=True)
            
            # Show all probabilities
            if show_probabilities:
                st.markdown("---")
                st.subheader("📊 Detailed Probabilities")
                
                # Create a dataframe
                prob_df = pd.DataFrame(result['sorted_probabilities'], columns=['Category', 'Probability'])
                prob_df['Percentage'] = prob_df['Probability'] * 100
                prob_df['Emoji'] = prob_df['Category'].map(CATEGORY_EMOJIS)
                
                # Display as bars
                for idx, row in prob_df.iterrows():
                    cat = row['Category']
                    prob = row['Probability']
                    pct = row['Percentage']
                    emoji = row['Emoji']
                    color = CATEGORY_COLORS.get(cat, '#666')
                    
                    st.markdown(f"""
                    <div style="margin: 0.5rem 0;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: bold;">{emoji} {cat}</span>
                            <span style="color: {color}; font-weight: bold;">{pct:.2f}%</span>
                        </div>
                        <div style="background-color: #f0f0f0; border-radius: 10px; height: 25px; margin-top: 5px;">
                            <div style="background: linear-gradient(90deg, {color}, {color}88); 
                                        width: {pct}%; height: 100%; border-radius: 10px;
                                        transition: width 0.5s ease;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Visualization
            if show_visualization:
                st.markdown("---")
                st.subheader("📈 Probability Distribution")
                
                # Create bar chart
                fig = px.bar(
                    prob_df,
                    x='Category',
                    y='Percentage',
                    color='Category',
                    color_discrete_map=CATEGORY_COLORS,
                    text='Percentage'
                )
                fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                fig.update_layout(
                    showlegend=False,
                    height=400,
                    xaxis_title="Mental Health Category",
                    yaxis_title="Probability (%)",
                    yaxis_range=[0, 100]
                )
                st.plotly_chart(fig, use_container_width=True)
    
    elif analyze_button and not user_input.strip():
        st.warning("⚠️ Please enter some text to analyze.")

# ============================================================================
# TAB 2: BATCH ANALYSIS
# ============================================================================

with tab2:
    st.header("Batch Text Analysis")
    st.info("Analyze multiple texts at once by entering them line by line or uploading a CSV file.")
    
    # Option 1: Text area
    st.subheader("Option 1: Enter Multiple Texts")
    batch_input = st.text_area(
        "Enter texts (one per line):",
        height=200,
        placeholder="I'm feeling great today!\nI'm so worried about everything.\nWork is really stressful.",
        help="Enter multiple texts, one per line"
    )
    
    # Option 2: File upload
    st.subheader("Option 2: Upload CSV File")
    uploaded_file = st.file_uploader(
        "Upload CSV with a 'text' column",
        type=['csv'],
        help="CSV file should have a column named 'text' containing the texts to analyze"
    )
    
    if st.button("🚀 Analyze Batch", type="primary"):
        texts_to_analyze = []
        
        # Get texts from text area
        if batch_input.strip():
            texts_to_analyze.extend([line.strip() for line in batch_input.split('\n') if line.strip()])
        
        # Get texts from uploaded file
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                if 'text' in df_upload.columns:
                    texts_to_analyze.extend(df_upload['text'].dropna().tolist())
                else:
                    st.error("❌ CSV file must have a 'text' column")
            except Exception as e:
                st.error(f"❌ Error reading CSV file: {e}")
        
        if texts_to_analyze:
            st.markdown("---")
            st.subheader(f"Analyzing {len(texts_to_analyze)} texts...")
            
            # Progress bar
            progress_bar = st.progress(0)
            results_list = []
            
            for idx, text in enumerate(texts_to_analyze):
                result = predict_sentiment(text, model, vectorizer, idx_to_label)
                results_list.append({
                    'Text': text[:100] + '...' if len(text) > 100 else text,
                    'Full_Text': text,
                    'Predicted_Category': result['predicted_label'],
                    'Confidence': result['confidence']
                })
                progress_bar.progress((idx + 1) / len(texts_to_analyze))
            
            # Create results dataframe
            results_df = pd.DataFrame(results_list)
            
            # Summary statistics
            st.markdown("---")
            st.subheader("📊 Batch Analysis Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0;">{len(texts_to_analyze)}</h3>
                    <p style="margin: 0; opacity: 0.9;">Total Texts</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                avg_confidence = results_df['Confidence'].mean()
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0;">{avg_confidence*100:.1f}%</h3>
                    <p style="margin: 0; opacity: 0.9;">Avg Confidence</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                most_common = results_df['Predicted_Category'].mode()[0]
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0;">{most_common}</h3>
                    <p style="margin: 0; opacity: 0.9;">Most Common</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                unique_categories = results_df['Predicted_Category'].nunique()
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0;">{unique_categories}</h3>
                    <p style="margin: 0; opacity: 0.9;">Unique Categories</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Category distribution
            st.markdown("---")
            st.subheader("📈 Category Distribution")
            
            category_counts = results_df['Predicted_Category'].value_counts()
            
            fig = px.pie(
                values=category_counts.values,
                names=category_counts.index,
                color=category_counts.index,
                color_discrete_map=CATEGORY_COLORS,
                hole=0.4
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed results table
            st.markdown("---")
            st.subheader("📋 Detailed Results")
            
            # Add emoji column
            results_df['Category'] = results_df['Predicted_Category'].map(lambda x: f"{CATEGORY_EMOJIS.get(x, '')} {x}")
            results_df['Confidence %'] = (results_df['Confidence'] * 100).round(2)
            
            # Display table
            st.dataframe(
                results_df[['Text', 'Category', 'Confidence %']],
                use_container_width=True,
                height=400
            )
            
            # Download results
            csv = results_df[['Full_Text', 'Predicted_Category', 'Confidence']].to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name=f"mental_health_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        else:
            st.warning("⚠️ Please enter texts or upload a CSV file to analyze.")

# ============================================================================
# TAB 3: ANALYTICS DASHBOARD
# ============================================================================

with tab3:
    st.header("📈 Model Analytics Dashboard")
    
    if metadata:
        st.subheader("Model Performance Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Accuracy",
                f"{metadata.get('validation_accuracy', 0)*100:.2f}%",
                help="Overall classification accuracy on validation set"
            )
        
        with col2:
            st.metric(
                "F1-Score",
                f"{metadata.get('validation_f1', 0)*100:.2f}%",
                help="Weighted F1-score (harmonic mean of precision and recall)"
            )
        
        with col3:
            st.metric(
                "Classes",
                metadata.get('num_classes', 0),
                help="Number of mental health categories"
            )
        
        st.markdown("---")
        
        # Model details
        st.subheader("🔧 Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **Model Details:**
            - Model Type: {metadata.get('model_name', 'N/A')}
            - Vectorization: {metadata.get('vectorization', 'N/A')}
            - Features: {metadata.get('features', 0):,}
            - Training Samples: {metadata.get('training_samples', 0):,}
            """)
        
        with col2:
            st.markdown(f"""
            **Training Configuration:**
            - SMOTE Applied: {'Yes' if metadata.get('smote_applied', False) else 'No'}
            - Random Seed: {metadata.get('random_seed', 'N/A')}
            - Classes: {', '.join(metadata.get('class_names', []))}
            """)
        
        st.markdown("---")
        
        # Feature importance placeholder
        st.subheader("🔍 Feature Insights")
        st.info("""
        **Top Predictive Features:**
        - The model uses TF-IDF vectorization to identify important words
        - Words like "hopeless", "anxious", "stressed" are strong indicators
        - Context and combinations of words improve accuracy
        - Check the model training notebook for detailed feature importance analysis
        """)
    
    else:
        st.warning("⚠️ Model metadata not available")

# ============================================================================
# TAB 4: EXAMPLE TEXTS
# ============================================================================

with tab4:
    st.header("🧪 Try These Example Texts")
    st.info("Click on any example to analyze it instantly!")
    
    examples = {
        "Depression": [
            "I feel so hopeless and empty inside. Nothing brings me joy anymore and I just want to stay in bed all day.",
            "I'm worthless and nobody cares about me. Life feels meaningless and I don't see the point in anything."
        ],
        "Anxiety": [
            "I can't stop worrying about everything. My heart races and I feel like something terrible is going to happen.",
            "I'm constantly on edge and nervous. Every little thing makes me panic and I can't relax."
        ],
        "Stress": [
            "Work is overwhelming and I have so much on my plate. I feel exhausted and burned out.",
            "Everything is too much right now. I'm stressed about deadlines and feel pressure from all sides."
        ],
        "Normal": [
            "I had a great day today! Spent time with friends and feeling grateful for everything.",
            "Life is good. I'm happy with where I am and excited about the future."
        ],
        "Suicidal": [
            "I don't want to be here anymore. Everyone would be better off without me.",
            "I can't take this pain anymore. I feel like ending it all."
        ]
    }
    
    for category, texts in examples.items():
        with st.expander(f"{CATEGORY_EMOJIS.get(category, '📝')} {category} Examples", expanded=(category == "Depression")):
            for idx, text in enumerate(texts, 1):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**Example {idx}:** {text}")
                with col2:
                    if st.button(f"Analyze", key=f"example_{category}_{idx}"):
                        result = predict_sentiment(text, model, vectorizer, idx_to_label)
                        st.success(f"{CATEGORY_EMOJIS.get(result['predicted_label'], '🔍')} {result['predicted_label']} ({result['confidence']*100:.1f}%)")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem 0;">
    <p><strong>Mental Health Sentiment Detector</strong></p>
    <p>Built with ❤️ using Streamlit and Machine Learning</p>
    <p style="font-size: 0.8rem;">
        This tool is for educational purposes only. Always consult with healthcare professionals for mental health concerns.
    </p>
</div>
""", unsafe_allow_html=True)