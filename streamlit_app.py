"""
Streamlit Dashboard for ICU Early-Warning System

Professional healthcare-style dashboard with:
- Patient list panel
- Real-time vitals charts
- Anomaly score timeline
- Alert severity indicators
- Explanation panel
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generation.synthetic_data import ICUDataGenerator
from inference.anomaly_detector import AnomalyDetectionSystem
from evaluation.model_evaluator import ModelEvaluator

# Import visualization functions
try:
    from visualizations import (
        create_vital_distribution_chart,
        create_correlation_heatmap,
        create_trend_analysis_chart,
        create_vital_comparison_chart,
        create_statistical_summary_chart,
        create_anomaly_timeline_chart,
        create_vital_box_plot
    )
except ImportError:
    # Fallback if visualizations module doesn't exist
    def create_vital_distribution_chart(*args, **kwargs):
        return go.Figure()
    def create_correlation_heatmap(*args, **kwargs):
        return go.Figure()
    def create_trend_analysis_chart(*args, **kwargs):
        return go.Figure()
    def create_vital_comparison_chart(*args, **kwargs):
        return go.Figure()
    def create_statistical_summary_chart(*args, **kwargs):
        return go.Figure()
    def create_anomaly_timeline_chart(*args, **kwargs):
        return None
    def create_vital_box_plot(*args, **kwargs):
        return go.Figure()

# Import os for path checking
import os

# Page config
st.set_page_config(
    page_title="ICU Early-Warning System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional healthcare look - PURE WHITE THEME
st.markdown("""
    <style>
    /* ===== GLOBAL WHITE THEME ===== */
    
    /* Main app background - Pure white */
    .stApp {
        background-color: #ffffff !important;
    }
    
    /* Sidebar - Pure white to match */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e5e7eb;
    }
    
    /* Sidebar elements */
    .css-1d391kg, .css-1lcbmhc, .css-1y4p8pa {
        background-color: #ffffff !important;
    }
    
    /* Main container - Pure white */
    .main .block-container {
        background-color: #ffffff !important;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* All text elements - Dark for contrast */
    h1, h2, h3, h4, h5, h6, p, div, span, label {
        color: #111827 !important;
    }
    
    /* Header styling */
    .main-header {
        font-size: 2.75rem;
        font-weight: 800;
        color: #1e40af;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }
    
    /* Sidebar header styling */
    .css-1v0mbdj {
        color: #111827 !important;
    }
    
    /* Input fields - White with subtle border */
    .stSelectbox > div > div, .stTextInput > div > div > input {
        background-color: #ffffff !important;
        border: 1.5px solid #d1d5db !important;
        border-radius: 8px;
    }
    
    /* Sliders */
    .stSlider {
        background-color: #ffffff;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #2563eb !important;
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    .stButton > button:hover {
        background-color: #1d4ed8 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    /* Patient card - Subtle white with border */
    .patient-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 12px;
        border: 2px solid #e5e7eb;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    
    /* Alert styles - Light backgrounds with colored borders */
    .alert-critical {
        background-color: #fef2f2;
        border: 2px solid #dc2626;
        border-left: 6px solid #dc2626;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        color: #991b1b;
        box-shadow: 0 2px 4px rgba(220, 38, 38, 0.1);
    }
    .alert-high {
        background-color: #fffbeb;
        border: 2px solid #f59e0b;
        border-left: 6px solid #f59e0b;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        color: #92400e;
        box-shadow: 0 2px 4px rgba(245, 158, 11, 0.1);
    }
    .alert-medium {
        background-color: #eff6ff;
        border: 2px solid #3b82f6;
        border-left: 6px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        color: #1e40af;
        box-shadow: 0 2px 4px rgba(59, 130, 246, 0.1);
    }
    .alert-low {
        background-color: #f0fdf4;
        border: 2px solid #10b981;
        border-left: 6px solid #10b981;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        color: #065f46;
        box-shadow: 0 2px 4px rgba(16, 185, 129, 0.1);
    }
    
    /* Vital metrics - Clean white cards */
    .vital-metric {
        text-align: center;
        padding: 1rem;
        background-color: #ffffff;
        border: 2px solid #e5e7eb;
        border-radius: 12px;
        margin: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: all 0.2s;
    }
    
    .vital-metric:hover {
        border-color: #2563eb;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .vital-value {
        font-size: 2.25rem;
        font-weight: 700;
        color: #1e40af;
        line-height: 1.2;
    }
    
    .vital-label {
        font-size: 0.875rem;
        color: #6b7280;
        margin-top: 0.5rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Metrics styling */
    [data-testid="stMetricValue"] {
        color: #111827 !important;
        font-weight: 700;
    }
    
    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #ffffff;
        border-bottom: 2px solid #e5e7eb;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #6b7280;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        color: #2563eb !important;
        border-bottom: 3px solid #2563eb;
    }
    
    /* Dividers */
    hr {
        border-color: #e5e7eb;
        margin: 1.5rem 0;
    }
    
    /* Info boxes */
    .stInfo {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
    }
    
    /* Selectbox dropdown */
    .stSelectbox label {
        color: #374151 !important;
        font-weight: 600;
    }
    
    /* Make sure all Streamlit elements use white background */
    .element-container {
        background-color: #ffffff;
    }
    
    /* Remove any dark backgrounds */
    .css-1aumxhk, .css-1v0mbdj, .css-1d391kg {
        background-color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_detection_system(model_type: str = 'lstm', model_path: str = None):
    """Load anomaly detection system (cached)"""
    try:
        system = AnomalyDetectionSystem(model_type=model_type, model_path=model_path)
        return system
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


@st.cache_data
def generate_patient_data(n_normal: int = 10, n_gradual: int = 5, n_sudden: int = 5):
    """Generate synthetic patient data (cached)"""
    generator = ICUDataGenerator()
    dataset = generator.generate_dataset(
        n_normal=n_normal,
        n_gradual=n_gradual,
        n_sudden=n_sudden,
        duration_hours=48
    )
    return dataset


def get_severity_color(score: float) -> str:
    """Get severity color based on anomaly score"""
    if score >= 0.8:
        return 'red'
    elif score >= 0.6:
        return 'orange'
    elif score >= 0.4:
        return 'yellow'
    else:
        return 'green'


def get_severity_label(score: float) -> str:
    """Get severity label based on anomaly score"""
    if score >= 0.8:
        return 'Critical'
    elif score >= 0.6:
        return 'High'
    elif score >= 0.4:
        return 'Medium'
    else:
        return 'Low'


def create_vitals_chart(patient_df: pd.DataFrame, vital_cols: list):
    """Create interactive vitals chart"""
    fig = make_subplots(
        rows=len(vital_cols), cols=1,
        subplot_titles=vital_cols,
        vertical_spacing=0.08,
        shared_xaxes=True
    )
    
    for idx, vital in enumerate(vital_cols):
        fig.add_trace(
            go.Scatter(
                x=patient_df['timestamp'],
                y=patient_df[vital],
                mode='lines',
                name=vital,
                line=dict(color='#1f77b4', width=2),
                hovertemplate=f'<b>{vital}</b><br>Time: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>'
            ),
            row=idx+1, col=1
        )
    
    fig.update_layout(
        height=300 * len(vital_cols),
        showlegend=False,
        title_text="Patient Vitals Timeline",
        title_x=0.5,
        hovermode='x unified'
    )
    
    return fig


def create_anomaly_score_chart(timestamps: pd.Series, scores: np.ndarray, threshold: float = 0.5):
    """Create anomaly score timeline chart with pure white background"""
    fig = go.Figure()
    
    # Critical region background
    fig.add_hrect(
        y0=0.8, y1=1.0,
        fillcolor="#fee2e2", opacity=0.2,
        layer="below", line_width=0,
        annotation_text="Critical Zone", annotation_position="left",
        annotation_font=dict(color='#991b1b', size=10)
    )
    
    # High region background
    fig.add_hrect(
        y0=0.6, y1=0.8,
        fillcolor="#fef3c7", opacity=0.2,
        layer="below", line_width=0,
        annotation_text="High Risk", annotation_position="left",
        annotation_font=dict(color='#92400e', size=10)
    )
    
    # Anomaly scores line
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=scores,
        mode='lines',
        name='Anomaly Score',
        line=dict(color='#2563eb', width=3),
        fill='tozeroy',
        fillcolor='rgba(37, 99, 235, 0.15)',
        hovertemplate='<b>Anomaly Score</b><br>Time: %{x}<br>Score: %{y:.3f}<extra></extra>'
    ))
    
    # Threshold line
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#dc2626",
        line_width=2,
        annotation_text=f"Alert Threshold ({threshold:.2f})",
        annotation_position="right",
        annotation_font=dict(color='#dc2626', size=11, family='Arial')
    )
    
    fig.update_layout(
        title=dict(
            text="Anomaly Detection Score Timeline",
            font=dict(size=20, color='#111827', family='Arial')
        ),
        xaxis_title=dict(text="Time", font=dict(size=13, color='#374151')),
        yaxis_title=dict(text="Anomaly Score", font=dict(size=13, color='#374151')),
        height=450,
        hovermode='x unified',
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827', size=12, family='Arial'),
        margin=dict(l=60, r=60, t=70, b=60),
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='#e5e7eb',
            linecolor='#d1d5db',
            linewidth=1
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='#e5e7eb',
            linecolor='#d1d5db',
            linewidth=1,
            range=[0, 1.05]
        )
    )
    
    return fig


def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 ICU Early-Warning System</h1>', unsafe_allow_html=True)
    st.markdown("### Real-time Anomaly Detection for Patient Vitals")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        model_type = st.selectbox(
            "Model Type",
            ["isolation_forest", "lstm", "autoencoder"],
            index=0,
            help="Isolation Forest is fastest and already trained. Use this for testing."
        )
        
        model_path = st.text_input("Model Path (optional)", value="")
        
        st.divider()
        
        st.header("📊 Data Generation")
        n_normal = st.slider("Normal Patients", 5, 20, 10)
        n_gradual = st.slider("Gradual Deterioration", 3, 15, 5)
        n_sudden = st.slider("Sudden Anomaly", 3, 15, 5)
        
        if st.button("🔄 Generate New Data"):
            st.cache_data.clear()
            st.rerun()
        
        st.divider()
        st.info("💡 Select a patient from the list to view detailed vitals and anomaly detection results.")
    
    # Load detection system
    detection_system = load_detection_system(
        model_type=model_type,
        model_path=model_path if model_path else None
    )
    
    if detection_system is None:
        st.error("⚠️ Model not available. Please train a model first or provide a model path.")
        return
    
    # Generate/load patient data
    with st.spinner("Loading patient data..."):
        dataset = generate_patient_data(n_normal, n_gradual, n_sudden)
    
    # Patient list panel
    st.header("👥 Patient List")
    
    # Get unique patients
    patient_ids = sorted(dataset['patient_id'].unique())
    
    # Create patient status overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Patients", len(patient_ids))
    
    with col2:
        total_records = len(dataset)
        st.metric("Total Records", f"{total_records:,}")
    
    with col3:
        anomaly_rate = dataset['anomaly'].mean() * 100 if 'anomaly' in dataset.columns else 0
        st.metric("Anomaly Rate", f"{anomaly_rate:.1f}%")
    
    with col4:
        st.metric("Data Duration", "48 hours")
    
    st.divider()
    
    # Patient selection
    selected_patient = st.selectbox(
        "Select Patient",
        patient_ids,
        key="patient_selector"
    )
    
    if selected_patient:
        # Filter patient data
        patient_df = dataset[dataset['patient_id'] == selected_patient].copy()
        patient_df = patient_df.sort_values('timestamp')
        
        # Check if model is available
        model_available = detection_system is not None
        
        # Detect anomalies
        anomaly_results = []
        if model_available:
            with st.spinner("Analyzing patient vitals..."):
                try:
                    normal_patients = dataset[dataset['patient_id'].str.contains('NORMAL', na=False)]
                    if len(normal_patients) > 0:
                        detection_system.set_baseline(normal_patients)
                    anomaly_results = detection_system.detect_anomalies(dataset, selected_patient)
                except Exception as e:
                    st.warning(f"⚠️ Anomaly detection unavailable: {str(e)}. Graphs will still display.")
                    anomaly_results = []
        
        # Patient overview cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"**Patient ID:** {selected_patient}")
            st.markdown(f"**Total Records:** {len(patient_df)}")
        
        with col2:
            anomalies_detected = len(anomaly_results)
            st.metric("Alerts", anomalies_detected)
        
        with col3:
            if anomalies_detected > 0:
                max_score = max([r['anomaly_score'] for r in anomaly_results])
                severity = get_severity_label(max_score)
                st.metric("Max Severity", severity)
        
        st.divider()
        
        # Alert panel (only show if model is available)
        if model_available and anomaly_results:
            st.header("🚨 Active Alerts")
            
            # Sort by score (highest first)
            anomaly_results_sorted = sorted(
                anomaly_results,
                key=lambda x: x['anomaly_score'],
                reverse=True
            )
            
            for result in anomaly_results_sorted[:5]:  # Show top 5
                score = result['anomaly_score']
                severity = get_severity_label(score)
                severity_lower = severity.lower()
                
                explanation = result.get('explanation', {})
                if isinstance(explanation, dict):
                    explanation_text = explanation.get('explanation_text', 'Anomaly detected')
                else:
                    explanation_text = str(explanation)
                
                st.markdown(f"""
                    <div class="alert-{severity_lower}">
                        <strong>🔴 {severity} Alert</strong> | 
                        Score: {score:.3f} | 
                        Time: {result['timestamp']}<br>
                        {explanation_text}
                    </div>
                """, unsafe_allow_html=True)
        elif not model_available:
            st.info("💡 **Tip**: Train models using `python train_models.py` to enable anomaly detection and alerts.")
        
        # Main content area - MORE TABS WITH MORE VISUALIZATIONS
        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "📈 Vitals Timeline", 
            "🎯 Anomaly Scores", 
            "📊 Statistics", 
            "🔗 Correlations",
            "📉 Trends",
            "📦 Distributions",
            "🔍 Explanations"
        ])
        
        with tab1:
            st.subheader("Patient Vitals Over Time")
            
            vital_cols = [col for col in patient_df.columns 
                         if col not in ['patient_id', 'timestamp', 'anomaly'] 
                         and not col.endswith('_anomaly')]
            
            if vital_cols:
                fig = create_vitals_chart(patient_df, vital_cols)
                st.plotly_chart(fig, use_container_width=True)
                
                # Current vitals metrics
                st.subheader("Current Vitals")
                latest_vitals = patient_df[vital_cols].iloc[-1]
                
                cols = st.columns(len(vital_cols))
                for idx, (vital, value) in enumerate(latest_vitals.items()):
                    with cols[idx]:
                        st.markdown(f"""
                            <div class="vital-metric">
                                <div class="vital-value">{value:.1f}</div>
                                <div class="vital-label">{vital.replace('_', ' ').title()}</div>
                            </div>
                        """, unsafe_allow_html=True)
        
        with tab2:
            st.subheader("Anomaly Detection Scores")
            
            # Anomaly timeline if available
            if model_available and anomaly_results:
                st.markdown("**Anomaly Detection Events Timeline**")
                fig_anom_timeline = create_anomaly_timeline_chart(patient_df, anomaly_results)
                if fig_anom_timeline:
                    st.plotly_chart(fig_anom_timeline, use_container_width=True)
                st.divider()
            
            if model_available and detection_system is not None:
                # Get anomaly scores for all windows
                try:
                    # Preprocess patient data (fit scaler if not already fitted)
                    X, _ = detection_system.preprocessor.preprocess_patient_data(
                        dataset, selected_patient, fit_scaler=not detection_system.preprocessor.is_fitted
                    )
                    
                    if len(X) == 0:
                        st.warning("Insufficient data for anomaly score calculation. Need at least {} samples.".format(detection_system.window_size))
                    else:
                        scores = detection_system.model.predict(X)
                        
                        # Create timestamps for windows (use end of each window)
                        window_timestamps = []
                        patient_sorted = patient_df.sort_values('timestamp')
                        window_size = detection_system.window_size
                        stride = detection_system.preprocessor.stride
                        
                        for i in range(len(scores)):
                            idx = i * stride + window_size - 1
                            if idx < len(patient_sorted):
                                window_timestamps.append(patient_sorted['timestamp'].iloc[idx])
                            else:
                                window_timestamps.append(patient_sorted['timestamp'].iloc[-1])
                    
                        window_timestamps = pd.Series(window_timestamps)
                        
                        # Create chart
                        threshold = detection_system.model.threshold if hasattr(detection_system.model, 'threshold') and detection_system.model.threshold is not None else 0.5
                        fig = create_anomaly_score_chart(window_timestamps, scores, threshold)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Score statistics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Mean Score", f"{np.mean(scores):.3f}")
                        with col2:
                            st.metric("Max Score", f"{np.max(scores):.3f}")
                        with col3:
                            st.metric("Anomalies", f"{(scores >= threshold).sum()}")
                        with col4:
                            st.metric("Threshold", f"{threshold:.3f}")
                
                except Exception as e:
                    st.error(f"Error generating anomaly scores: {e}")
                    import traceback
                    if st.checkbox("Show error details"):
                        st.code(traceback.format_exc())
            else:
                st.info("📊 **Anomaly scores will appear here once models are trained.**")
                st.markdown("""
                To train models, run in terminal:
                ```bash
                python train_models.py --epochs 20
                ```
                """)
                
                # Show a placeholder chart with ground truth anomalies if available
                if 'anomaly' in patient_df.columns:
                    st.subheader("Ground Truth Anomaly Labels")
                    fig_gt = go.Figure()
                    fig_gt.add_trace(go.Scatter(
                        x=patient_df['timestamp'],
                        y=patient_df['anomaly'],
                        mode='lines',
                        name='Ground Truth Anomalies',
                        line=dict(color='red', width=2),
                        fill='tozeroy',
                        fillcolor='rgba(220, 38, 38, 0.2)'
                    ))
                    fig_gt.update_layout(
                        title="Known Anomalies (Ground Truth)",
                        xaxis_title="Time",
                        yaxis_title="Anomaly (1=Anomaly, 0=Normal)",
                        height=400,
                        plot_bgcolor='white',
                        paper_bgcolor='white'
                    )
                    st.plotly_chart(fig_gt, use_container_width=True)
        
        with tab3:
            st.subheader("Statistical Summary")
            
            if vital_cols:
                # Statistical summary chart
                st.markdown("**Mean, Standard Deviation, Min, and Max for each Vital Sign**")
                fig_stats = create_statistical_summary_chart(patient_df, vital_cols)
                st.plotly_chart(fig_stats, use_container_width=True)
                
                st.divider()
                
                # Detailed statistics table
                st.markdown("**Detailed Statistics Table**")
                stats_data = []
                for vital in vital_cols:
                    stats_data.append({
                        'Vital Sign': vital.replace('_', ' ').title(),
                        'Mean': f"{patient_df[vital].mean():.2f}",
                        'Std Dev': f"{patient_df[vital].std():.2f}",
                        'Min': f"{patient_df[vital].min():.2f}",
                        'Max': f"{patient_df[vital].max():.2f}",
                        'Median': f"{patient_df[vital].median():.2f}",
                        '25th Percentile': f"{patient_df[vital].quantile(0.25):.2f}",
                        '75th Percentile': f"{patient_df[vital].quantile(0.75):.2f}"
                    })
                
                stats_df = pd.DataFrame(stats_data)
                st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
        with tab4:
            st.subheader("Vital Signs Correlation Analysis")
            
            if vital_cols and len(vital_cols) > 1:
                st.markdown("**Correlation Matrix** - Shows how vitals relate to each other")
                fig_corr = create_correlation_heatmap(patient_df, vital_cols)
                st.plotly_chart(fig_corr, use_container_width=True)
                
                st.markdown("""
                **Interpretation:**
                - **+1.0**: Perfect positive correlation
                - **0.0**: No correlation
                - **-1.0**: Perfect negative correlation
                - Values closer to ±1 indicate stronger relationships
                """)
        
        with tab5:
            st.subheader("Trend Analysis with Moving Averages")
            
            if vital_cols:
                st.markdown("**Trend Analysis** - Shows raw data and 7-point moving average")
                fig_trend = create_trend_analysis_chart(patient_df, vital_cols)
                st.plotly_chart(fig_trend, use_container_width=True)
                
                st.info("💡 The moving average (thick line) helps identify trends by smoothing out short-term fluctuations.")
        
        with tab6:
            st.subheader("Distribution Analysis")
            
            if vital_cols:
                # Histograms
                st.markdown("**Histogram Distribution** - Shows value frequency")
                fig_dist = create_vital_distribution_chart(patient_df, vital_cols)
                st.plotly_chart(fig_dist, use_container_width=True)
                
                st.divider()
                
                # Box plots
                st.markdown("**Box Plot Distribution** - Shows quartiles, median, and outliers")
                fig_box = create_vital_box_plot(patient_df, vital_cols)
                st.plotly_chart(fig_box, use_container_width=True)
                
                st.markdown("""
                **Box Plot Guide:**
                - **Box**: Interquartile range (25th to 75th percentile)
                - **Line in box**: Median
                - **Whiskers**: Min/Max (excluding outliers)
                - **Dots**: Outliers
                """)
        
        with tab7:
            st.subheader("Anomaly Explanations")
            
            if model_available and anomaly_results:
                anomaly_results_sorted = sorted(
                    anomaly_results,
                    key=lambda x: x['anomaly_score'],
                    reverse=True
                )
                for idx, result in enumerate(anomaly_results_sorted[:10]):  # Top 10
                    with st.expander(f"Alert #{idx+1} - {result['timestamp']} (Score: {result['anomaly_score']:.3f})"):
                        explanation = result.get('explanation', {})
                        
                        if isinstance(explanation, dict):
                            st.markdown(f"**Explanation:** {explanation.get('explanation_text', 'N/A')}")
                            st.markdown(f"**Severity:** {explanation.get('severity', 'N/A')}")
                            
                            # Top contributing vitals
                            top_vitals = explanation.get('top_contributing_vitals', [])
                            if top_vitals:
                                st.markdown("**Contributing Vitals:**")
                                for vital_info in top_vitals:
                                    vital_name = vital_info.get('vital_display', vital_info.get('vital', 'Unknown'))
                                    contribution = vital_info.get('contribution', 0)
                                    trend = vital_info.get('trend', 'unknown')
                                    
                                    st.markdown(f"- **{vital_name}**: {contribution*100:.1f}% contribution | Trend: {trend}")
                        else:
                            st.text(str(explanation))
            elif not model_available:
                st.info("📝 **Explanations will appear here once models are trained and anomalies are detected.**")
            else:
                st.info("No anomalies detected for this patient.")


if __name__ == "__main__":
    main()

