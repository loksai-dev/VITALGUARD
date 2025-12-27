"""
Explainability Module

Provides human-readable explanations for anomaly detections:
- Which vitals contributed to the alert
- Trend deviations
- Temporal patterns
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta


class AnomalyExplainer:
    """Generate explanations for anomaly detections"""
    
    def __init__(self, vital_names: List[str]):
        """
        Args:
            vital_names: List of vital sign names in order
        """
        self.vital_names = vital_names
        self.vital_descriptions = {
            'heart_rate': 'Heart Rate',
            'systolic_bp': 'Systolic Blood Pressure',
            'diastolic_bp': 'Diastolic Blood Pressure',
            'spo2': 'Oxygen Saturation (SpO₂)',
            'glucose': 'Blood Glucose',
            'respiratory_rate': 'Respiratory Rate',
            'temperature': 'Body Temperature'
        }
    
    def calculate_feature_contributions(self, window: np.ndarray, 
                                       baseline: np.ndarray) -> Dict[str, float]:
        """
        Calculate contribution of each vital to anomaly score
        
        Args:
            window: Current window (window_size, n_features)
            baseline: Baseline/normal values (window_size, n_features)
        """
        # Calculate deviations for each feature
        deviations = np.abs(window - baseline)
        # Average deviation across time window
        feature_deviations = np.mean(deviations, axis=0)
        
        # Normalize to get relative contributions
        total_deviation = np.sum(feature_deviations)
        if total_deviation > 0:
            contributions = feature_deviations / total_deviation
        else:
            contributions = np.zeros(len(feature_deviations))
        
        contribution_dict = {}
        for i, vital in enumerate(self.vital_names):
            contribution_dict[vital] = float(contributions[i])
        
        return contribution_dict
    
    def detect_trends(self, window: np.ndarray, vital_idx: int) -> Dict[str, any]:
        """
        Detect trends in a vital sign over the window
        
        Returns:
            Dictionary with trend information
        """
        vital_values = window[:, vital_idx]
        
        # Remove NaN values
        valid_mask = ~np.isnan(vital_values)
        if np.sum(valid_mask) < 2:
            return {'trend': 'insufficient_data', 'slope': 0, 'magnitude': 0}
        
        valid_values = vital_values[valid_mask]
        time_points = np.arange(len(valid_values))
        
        # Linear regression to find trend
        coeffs = np.polyfit(time_points, valid_values, 1)
        slope = coeffs[0]
        
        # Calculate magnitude (percentage change)
        if len(valid_values) > 0 and valid_values[0] != 0:
            magnitude = abs((valid_values[-1] - valid_values[0]) / valid_values[0]) * 100
        else:
            magnitude = 0
        
        if slope > 0.01:
            trend = 'increasing'
        elif slope < -0.01:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'slope': float(slope),
            'magnitude': float(magnitude),
            'start_value': float(valid_values[0]),
            'end_value': float(valid_values[-1])
        }
    
    def generate_explanation(self, window: np.ndarray, baseline: np.ndarray,
                            anomaly_score: float, window_duration_min: int = 5,
                            top_k: int = 3) -> Dict[str, any]:
        """
        Generate human-readable explanation for an anomaly
        
        Args:
            window: Current window data
            baseline: Baseline normal data
            anomaly_score: Anomaly score (0-1)
            window_duration_min: Duration of window in minutes
            top_k: Number of top contributing vitals to highlight
        """
        # Calculate feature contributions
        contributions = self.calculate_feature_contributions(window, baseline)
        
        # Sort by contribution
        sorted_contributions = sorted(
            contributions.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Get top contributing vitals
        top_vitals = sorted_contributions[:top_k]
        
        # Generate explanations for top vitals
        vital_explanations = []
        for vital, contribution in top_vitals:
            vital_idx = self.vital_names.index(vital)
            trend_info = self.detect_trends(window, vital_idx)
            
            vital_explanations.append({
                'vital': vital,
                'vital_display': self.vital_descriptions.get(vital, vital),
                'contribution': contribution,
                'trend': trend_info['trend'],
                'magnitude': trend_info['magnitude'],
                'start_value': trend_info.get('start_value', 0),
                'end_value': trend_info.get('end_value', 0)
            })
        
        # Generate human-readable text explanation
        text_parts = []
        for vital_exp in vital_explanations[:2]:  # Top 2 for brevity
            vital_name = vital_exp['vital_display']
            trend = vital_exp['trend']
            magnitude = vital_exp['magnitude']
            
            if trend == 'increasing':
                text_parts.append(f"{vital_name} rising ({magnitude:.1f}% increase)")
            elif trend == 'decreasing':
                text_parts.append(f"{vital_name} dropping ({magnitude:.1f}% decrease)")
            else:
                text_parts.append(f"{vital_name} showing abnormal pattern")
        
        explanation_text = " and ".join(text_parts)
        if len(vital_explanations) > 2:
            explanation_text += f" over {window_duration_min} minutes"
        
        # Determine severity
        if anomaly_score >= 0.8:
            severity = 'Critical'
            severity_color = 'red'
        elif anomaly_score >= 0.6:
            severity = 'High'
            severity_color = 'orange'
        elif anomaly_score >= 0.4:
            severity = 'Medium'
            severity_color = 'yellow'
        else:
            severity = 'Low'
            severity_color = 'blue'
        
        return {
            'explanation_text': explanation_text,
            'severity': severity,
            'severity_color': severity_color,
            'anomaly_score': float(anomaly_score),
            'top_contributing_vitals': vital_explanations,
            'timestamp': datetime.now().isoformat()
        }
    
    def explain_window_anomaly(self, window: np.ndarray, baseline_mean: np.ndarray,
                               anomaly_score: float, window_size: int = 60,
                               sampling_interval_min: int = 5) -> Dict[str, any]:
        """
        Generate explanation for a window anomaly
        
        Args:
            window: Window data (window_size, n_features)
            baseline_mean: Mean baseline values (n_features,) - expand to window
            anomaly_score: Anomaly score
            window_size: Size of window in samples
            sampling_interval_min: Sampling interval in minutes
        """
        # Expand baseline to window shape
        baseline = np.tile(baseline_mean, (window_size, 1))
        
        window_duration = window_size * sampling_interval_min
        
        return self.generate_explanation(
            window, baseline, anomaly_score, window_duration
        )

