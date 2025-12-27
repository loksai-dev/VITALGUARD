"""
Additional visualization functions for the ICU dashboard
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def create_vital_distribution_chart(patient_df: pd.DataFrame, vital_cols: list):
    """Create distribution/histogram charts for each vital"""
    n_cols = len(vital_cols)
    fig = make_subplots(
        rows=(n_cols + 1) // 2, cols=2,
        subplot_titles=[col.replace('_', ' ').title() for col in vital_cols],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    colors = ['#2563eb', '#dc2626', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#ca8a04']
    
    for idx, vital in enumerate(vital_cols):
        row = (idx // 2) + 1
        col = (idx % 2) + 1
        color = colors[idx % len(colors)]
        
        fig.add_trace(
            go.Histogram(
                x=patient_df[vital],
                nbinsx=30,
                name=vital,
                marker_color=color,
                opacity=0.7,
                hovertemplate=f'<b>{vital.replace("_", " ").title()}</b><br>Value: %{{x}}<br>Count: %{{y}}<extra></extra>'
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        height=300 * ((n_cols + 1) // 2),
        showlegend=False,
        title_text="Vital Signs Distribution",
        title_x=0.5,
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827')
    )
    
    return fig


def create_correlation_heatmap(patient_df: pd.DataFrame, vital_cols: list):
    """Create correlation heatmap between vitals"""
    corr_matrix = patient_df[vital_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=[col.replace('_', ' ').title() for col in corr_matrix.columns],
        y=[col.replace('_', ' ').title() for col in corr_matrix.index],
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Vital Signs Correlation Matrix",
        height=500,
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827')
    )
    
    return fig


def create_trend_analysis_chart(patient_df: pd.DataFrame, vital_cols: list):
    """Create trend analysis with moving averages"""
    fig = make_subplots(
        rows=len(vital_cols), cols=1,
        subplot_titles=[col.replace('_', ' ').title() + " (with Trend)" for col in vital_cols],
        vertical_spacing=0.08,
        shared_xaxes=True
    )
    
    colors = ['#2563eb', '#dc2626', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#ca8a04']
    
    for idx, vital in enumerate(vital_cols):
        color = colors[idx % len(colors)]
        
        # Original data
        fig.add_trace(
            go.Scatter(
                x=patient_df['timestamp'],
                y=patient_df[vital],
                mode='lines',
                name='Raw Data',
                line=dict(color=color, width=1.5),
                opacity=0.4,
                hovertemplate=f'<b>{vital.replace("_", " ").title()}</b><br>Time: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>'
            ),
            row=idx+1, col=1
        )
        
        # Moving average (7-point)
        if len(patient_df) > 7:
            ma = patient_df[vital].rolling(window=7, center=True).mean()
            fig.add_trace(
                go.Scatter(
                    x=patient_df['timestamp'],
                    y=ma,
                    mode='lines',
                    name='Moving Average',
                    line=dict(color=color, width=3),
                    hovertemplate=f'<b>MA {vital.replace("_", " ").title()}</b><br>Time: %{{x}}<br>Value: %{{y:.2f}}<extra></extra>'
                ),
                row=idx+1, col=1
            )
    
    fig.update_layout(
        height=250 * len(vital_cols),
        showlegend=False,
        title_text="Trend Analysis with Moving Averages",
        title_x=0.5,
        hovermode='x unified',
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827')
    )
    
    return fig


def create_vital_comparison_chart(patient_df: pd.DataFrame, vital_cols: list):
    """Create normalized comparison chart of all vitals"""
    fig = go.Figure()
    
    colors = ['#2563eb', '#dc2626', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#ca8a04']
    
    for idx, vital in enumerate(vital_cols):
        # Normalize to 0-1 range for comparison
        values = patient_df[vital].values
        normalized = (values - values.min()) / (values.max() - values.min() + 1e-10)
        
        fig.add_trace(go.Scatter(
            x=patient_df['timestamp'],
            y=normalized,
            mode='lines',
            name=vital.replace('_', ' ').title(),
            line=dict(color=colors[idx % len(colors)], width=2),
            hovertemplate=f'<b>{vital.replace("_", " ").title()}</b><br>Time: %{{x}}<br>Normalized: %{{y:.3f}}<extra></extra>'
        ))
    
    fig.update_layout(
        title="Normalized Vital Signs Comparison",
        xaxis_title="Time",
        yaxis_title="Normalized Value (0-1)",
        height=400,
        hovermode='x unified',
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig


def create_statistical_summary_chart(patient_df: pd.DataFrame, vital_cols: list):
    """Create statistical summary (mean, std, min, max) for each vital"""
    stats_data = []
    for vital in vital_cols:
        stats_data.append({
            'Vital': vital.replace('_', ' ').title(),
            'Mean': patient_df[vital].mean(),
            'Std': patient_df[vital].std(),
            'Min': patient_df[vital].min(),
            'Max': patient_df[vital].max()
        })
    
    stats_df = pd.DataFrame(stats_data)
    
    fig = go.Figure()
    
    vitals = stats_df['Vital'].values
    x_pos = np.arange(len(vitals))
    
    fig.add_trace(go.Bar(
        name='Mean',
        x=vitals,
        y=stats_df['Mean'],
        marker_color='#2563eb',
        error_y=dict(type='data', array=stats_df['Std'], color='#1e40af'),
        hovertemplate='<b>%{x}</b><br>Mean: %{y:.2f}<br>Std: %{customdata:.2f}<extra></extra>',
        customdata=stats_df['Std']
    ))
    
    fig.add_trace(go.Scatter(
        name='Min',
        x=vitals,
        y=stats_df['Min'],
        mode='markers',
        marker=dict(color='#16a34a', size=10, symbol='triangle-down'),
        hovertemplate='<b>%{x}</b><br>Min: %{y:.2f}<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        name='Max',
        x=vitals,
        y=stats_df['Max'],
        mode='markers',
        marker=dict(color='#dc2626', size=10, symbol='triangle-up'),
        hovertemplate='<b>%{x}</b><br>Max: %{y:.2f}<extra></extra>'
    ))
    
    fig.update_layout(
        title="Statistical Summary of Vital Signs",
        xaxis_title="Vital Sign",
        yaxis_title="Value",
        height=450,
        barmode='group',
        hovermode='x unified',
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig


def create_anomaly_timeline_chart(patient_df: pd.DataFrame, anomaly_results: list):
    """Create timeline showing when anomalies occurred"""
    if not anomaly_results:
        return None
    
    fig = go.Figure()
    
    # Extract anomaly timestamps and scores
    anomaly_times = [pd.to_datetime(r['timestamp']) for r in anomaly_results]
    anomaly_scores = [r['anomaly_score'] for r in anomaly_results]
    
    # Color by severity
    colors = []
    for score in anomaly_scores:
        if score >= 0.8:
            colors.append('#dc2626')
        elif score >= 0.6:
            colors.append('#f59e0b')
        elif score >= 0.4:
            colors.append('#3b82f6')
        else:
            colors.append('#10b981')
    
    fig.add_trace(go.Scatter(
        x=anomaly_times,
        y=anomaly_scores,
        mode='markers+lines',
        name='Anomalies',
        marker=dict(
            size=12,
            color=colors,
            line=dict(width=2, color='white')
        ),
        line=dict(color='#6b7280', width=1, dash='dot'),
        hovertemplate='<b>Anomaly Detected</b><br>Time: %{x}<br>Score: %{y:.3f}<extra></extra>'
    ))
    
    # Add severity zones
    fig.add_hrect(y0=0.8, y1=1.0, fillcolor="#fee2e2", opacity=0.2, layer="below")
    fig.add_hrect(y0=0.6, y1=0.8, fillcolor="#fef3c7", opacity=0.2, layer="below")
    
    fig.update_layout(
        title="Anomaly Detection Timeline",
        xaxis_title="Time",
        yaxis_title="Anomaly Score",
        height=400,
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827')
    )
    
    return fig


def create_vital_box_plot(patient_df: pd.DataFrame, vital_cols: list):
    """Create box plots for each vital sign"""
    fig = go.Figure()
    
    colors = ['#2563eb', '#dc2626', '#16a34a', '#ea580c', '#9333ea', '#0891b2', '#ca8a04']
    
    for idx, vital in enumerate(vital_cols):
        fig.add_trace(go.Box(
            y=patient_df[vital],
            name=vital.replace('_', ' ').title(),
            marker_color=colors[idx % len(colors)],
            boxmean='sd'
        ))
    
    fig.update_layout(
        title="Vital Signs Distribution (Box Plot)",
        xaxis_title="Vital Sign",
        yaxis_title="Value",
        height=500,
        plot_bgcolor='#ffffff',
        paper_bgcolor='#ffffff',
        font=dict(color='#111827'),
        showlegend=False
    )
    
    return fig

