"""Streamlit demo application for Student Performance Prediction."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import generate_student_data, preprocess_data
from src.models import StudentPerformancePredictor
from src.visualization import StudentPerformanceVisualizer

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    """Load sample student data."""
    return generate_student_data(n_samples=1000, seed=42)

@st.cache_resource
def load_trained_model():
    """Load or train a model for predictions."""
    # Generate data
    df = load_sample_data()
    X, y, scaler = preprocess_data(df)
    
    # Train a simple model for demo
    predictor = StudentPerformancePredictor(random_state=42)
    
    # Split data for training
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)
    
    # Train models
    predictor.train_models(X_train, y_train, X_val, y_val)
    
    return predictor, scaler, X.columns.tolist()

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Performance Prediction</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Overview", "Data Explorer", "Model Performance", "Predictions", "About"])
    
    # Load data and model
    with st.spinner("Loading data and training model..."):
        df = load_sample_data()
        predictor, scaler, feature_names = load_trained_model()
    
    if page == "Overview":
        show_overview(df)
    elif page == "Data Explorer":
        show_data_explorer(df)
    elif page == "Model Performance":
        show_model_performance(df, predictor)
    elif page == "Predictions":
        show_predictions(predictor, scaler, feature_names)
    elif page == "About":
        show_about()

def show_overview(df):
    """Show overview page."""
    st.header("📊 Dataset Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Students", len(df))
    
    with col2:
        st.metric("Average Performance", f"{df['performance_score'].mean():.1f}")
    
    with col3:
        st.metric("Performance Std Dev", f"{df['performance_score'].std():.1f}")
    
    with col4:
        st.metric("Features", len(df.columns) - 1)
    
    # Performance distribution
    st.subheader("Performance Score Distribution")
    fig = px.histogram(df, x='performance_score', nbins=30, 
                      title="Distribution of Student Performance Scores")
    fig.update_layout(xaxis_title="Performance Score", yaxis_title="Number of Students")
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature correlations
    st.subheader("Feature Correlations")
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    fig = px.imshow(corr_matrix, 
                   labels=dict(x="Features", y="Features", color="Correlation"),
                   x=corr_matrix.columns, y=corr_matrix.columns,
                   color_continuous_scale='RdBu',
                   aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

def show_data_explorer(df):
    """Show data exploration page."""
    st.header("🔍 Data Explorer")
    
    # Feature selection
    st.subheader("Feature Analysis")
    feature = st.selectbox("Select a feature to analyze", 
                          [col for col in df.columns if col != 'performance_score'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Feature distribution
        if df[feature].dtype in ['object', 'category']:
            fig = px.bar(df[feature].value_counts(), 
                        title=f"Distribution of {feature}")
        else:
            fig = px.histogram(df, x=feature, nbins=30,
                              title=f"Distribution of {feature}")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Feature vs Performance
        if df[feature].dtype in ['object', 'category']:
            fig = px.box(df, x=feature, y='performance_score',
                        title=f"{feature} vs Performance Score")
        else:
            fig = px.scatter(df, x=feature, y='performance_score',
                           title=f"{feature} vs Performance Score",
                           opacity=0.6)
        st.plotly_chart(fig, use_container_width=True)
    
    # Data table
    st.subheader("Sample Data")
    st.dataframe(df.head(100), use_container_width=True)

def show_model_performance(df, predictor):
    """Show model performance page."""
    st.header("🤖 Model Performance")
    
    # Get test results (simplified for demo)
    from sklearn.model_selection import train_test_split
    from src.data import preprocess_data
    
    X, y, _ = preprocess_data(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)
    
    # Train models if not already trained
    if not predictor.trained_models:
        predictor.train_models(X_train, y_train, X_val, y_val)
    
    test_results = predictor.evaluate_models(X_test, y_test)
    
    # Model leaderboard
    st.subheader("Model Leaderboard")
    leaderboard = predictor.get_model_leaderboard(test_results)
    st.dataframe(leaderboard, use_container_width=True)
    
    # Performance comparison
    st.subheader("Performance Metrics Comparison")
    
    metrics = ['rmse', 'mae', 'r2']
    fig = make_subplots(rows=1, cols=3, subplot_titles=[m.upper() for m in metrics])
    
    for i, metric in enumerate(metrics):
        models = list(test_results.keys())
        values = [test_results[model][metric] for model in models]
        
        fig.add_trace(
            go.Bar(x=models, y=values, name=metric.upper()),
            row=1, col=i+1
        )
    
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    st.subheader("Feature Importance")
    best_model = leaderboard.iloc[0]['Model']
    feature_importance = predictor.get_feature_importance(best_model)
    
    if feature_importance:
        importance_df = pd.DataFrame(list(feature_importance.items()), 
                                   columns=['Feature', 'Importance'])
        importance_df = importance_df.sort_values('Importance', ascending=True)
        
        fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                    title=f"Feature Importance - {best_model.replace('_', ' ').title()}")
        st.plotly_chart(fig, use_container_width=True)

def show_predictions(predictor, scaler, feature_names):
    """Show predictions page."""
    st.header("🔮 Performance Predictions")
    
    st.markdown("""
    <div class="prediction-card">
        <h3>Predict Student Performance</h3>
        <p>Enter student information below to predict their academic performance.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input form
    st.subheader("Student Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        study_time = st.slider("Study Time (hours/week)", 0.0, 20.0, 4.0, 0.5)
        parental_involvement = st.slider("Parental Involvement", 0.0, 1.0, 0.5, 0.1)
        school_quality = st.slider("School Quality Score", 0.0, 1.0, 0.5, 0.1)
        sleep_hours = st.slider("Sleep Hours (per day)", 4.0, 12.0, 7.0, 0.5)
    
    with col2:
        previous_grades = st.slider("Previous Grades (%)", 0.0, 100.0, 75.0, 1.0)
        attendance_rate = st.slider("Attendance Rate", 0.0, 1.0, 0.9, 0.05)
        extracurricular_hours = st.slider("Extracurricular Hours (per week)", 0.0, 20.0, 2.0, 0.5)
        family_income = st.slider("Family Income Level", 0.0, 1.0, 0.5, 0.1)
    
    # Categorical features
    grade_level = st.selectbox("Grade Level", ['9th', '10th', '11th', '12th'])
    learning_style = st.selectbox("Learning Style", ['Visual', 'Auditory', 'Kinesthetic'])
    
    # Create input data
    input_data = {
        'study_time': study_time,
        'parental_involvement': parental_involvement,
        'school_quality_score': school_quality,
        'sleep_hours': sleep_hours,
        'previous_grades': previous_grades,
        'attendance_rate': attendance_rate,
        'extracurricular_hours': extracurricular_hours,
        'family_income_level': family_income,
        'grade_level': grade_level,
        'learning_style': learning_style
    }
    
    # Convert to DataFrame and preprocess
    input_df = pd.DataFrame([input_data])
    
    # Preprocess the input (simplified)
    categorical_cols = input_df.select_dtypes(include=['object']).columns
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
    
    # Ensure all features are present
    for feature in feature_names:
        if feature not in input_encoded.columns:
            input_encoded[feature] = 0
    
    input_encoded = input_encoded[feature_names]
    
    # Scale the input
    input_scaled = scaler.transform(input_encoded)
    input_scaled_df = pd.DataFrame(input_scaled, columns=feature_names)
    
    # Make prediction
    if st.button("Predict Performance", type="primary"):
        with st.spinner("Making prediction..."):
            prediction = predictor.predict_student_performance(input_scaled_df, 'gradient_boosting')[0]
            
            # Display result
            st.success(f"Predicted Performance Score: {prediction:.1f}")
            
            # Performance interpretation
            if prediction >= 90:
                performance_level = "Excellent"
                color = "green"
            elif prediction >= 80:
                performance_level = "Good"
                color = "blue"
            elif prediction >= 70:
                performance_level = "Average"
                color = "orange"
            else:
                performance_level = "Needs Improvement"
                color = "red"
            
            st.markdown(f"""
            <div style="background-color: {color}20; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid {color};">
                <h4>Performance Level: {performance_level}</h4>
                <p>Based on the input features, this student is predicted to perform at a {performance_level.lower()} level.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Feature impact analysis
            st.subheader("Feature Impact Analysis")
            feature_importance = predictor.get_feature_importance('gradient_boosting')
            
            if feature_importance:
                impact_data = []
                for feature, importance in feature_importance.items():
                    # Get the actual value for this feature
                    if feature in input_data:
                        value = input_data[feature]
                    else:
                        value = 0
                    impact_data.append({
                        'Feature': feature.replace('_', ' ').title(),
                        'Value': value,
                        'Importance': importance
                    })
                
                impact_df = pd.DataFrame(impact_data)
                impact_df = impact_df.sort_values('Importance', ascending=True)
                
                fig = px.bar(impact_df, x='Importance', y='Feature', orientation='h',
                           title="Feature Importance for This Prediction")
                st.plotly_chart(fig, use_container_width=True)

def show_about():
    """Show about page."""
    st.header("About This Application")
    
    st.markdown("""
    ## Student Performance Prediction System
    
    This application demonstrates a machine learning system for predicting student academic performance 
    based on various demographic, behavioral, and environmental factors.
    
    ### Features
    
    - **Multiple ML Models**: Linear regression, Random Forest, Gradient Boosting, Neural Networks, and more
    - **Comprehensive Evaluation**: RMSE, MAE, R², and MAPE metrics
    - **Feature Importance Analysis**: Understanding which factors most influence performance
    - **Interactive Predictions**: Real-time performance prediction for individual students
    - **Data Visualization**: Comprehensive charts and dashboards
    
    ### Use Cases
    
    - **Early Intervention**: Identify students at risk of poor performance
    - **Personalized Learning**: Tailor educational approaches based on predicted needs
    - **Resource Allocation**: Optimize school resources and support programs
    - **Policy Making**: Inform educational policies and interventions
    
    ### Technical Details
    
    - **Models**: 7 different machine learning algorithms
    - **Features**: 10+ student characteristics including study habits, family background, and school quality
    - **Evaluation**: Cross-validation and holdout testing
    - **Visualization**: Interactive plots using Plotly
    
    ### Disclaimer
    
    This is a research demonstration tool. Predictions should not be used as the sole basis for 
    educational decisions. Always consider individual circumstances and consult with educational professionals.
    
    ### Author
    
    **kryptologyst** - [GitHub](https://github.com/kryptologyst)
    
    This project is part of the Environmental & Social Applications research series.
    """)

if __name__ == "__main__":
    main()
