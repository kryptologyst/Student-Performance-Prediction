"""Visualization utilities for student performance prediction."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class StudentPerformanceVisualizer:
    """Class for creating visualizations of student performance data and model results."""
    
    def __init__(self):
        """Initialize the visualizer."""
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
    def plot_feature_distributions(self, df: pd.DataFrame, save_path: str = None) -> None:
        """Plot distributions of all features.
        
        Args:
            df: DataFrame with student data.
            save_path: Optional path to save the plot.
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                axes[i].hist(df[col], bins=30, alpha=0.7, color=self.colors[i % len(self.colors)])
                axes[i].set_title(f'Distribution of {col.replace("_", " ").title()}')
                axes[i].set_xlabel(col.replace("_", " ").title())
                axes[i].set_ylabel('Frequency')
        
        # Hide unused subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature distributions plot saved to {save_path}")
        
        plt.show()
    
    def plot_correlation_matrix(self, df: pd.DataFrame, save_path: str = None) -> None:
        """Plot correlation matrix of features.
        
        Args:
            df: DataFrame with student data.
            save_path: Optional path to save the plot.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        correlation_matrix = numeric_df.corr()
        
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', 
                   center=0, square=True, linewidths=0.5)
        plt.title('Feature Correlation Matrix')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Correlation matrix plot saved to {save_path}")
        
        plt.show()
    
    def plot_model_performance(self, results: Dict[str, Dict[str, float]], 
                             save_path: str = None) -> None:
        """Plot model performance comparison.
        
        Args:
            results: Dictionary with model results.
            save_path: Optional path to save the plot.
        """
        models = list(results.keys())
        metrics = ['rmse', 'mae', 'r2']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in models]
            bars = axes[i].bar(models, values, color=self.colors[:len(models)])
            axes[i].set_title(f'{metric.upper()} Comparison')
            axes[i].set_ylabel(metric.upper())
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model performance plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, importance_dict: Dict[str, float], 
                              model_name: str, save_path: str = None) -> None:
        """Plot feature importance for a model.
        
        Args:
            importance_dict: Dictionary of feature importance scores.
            model_name: Name of the model.
            save_path: Optional path to save the plot.
        """
        if not importance_dict:
            logger.warning(f"No feature importance available for {model_name}")
            return
        
        features = list(importance_dict.keys())
        importance = list(importance_dict.values())
        
        # Sort by importance
        sorted_data = sorted(zip(features, importance), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_data)
        
        plt.figure(figsize=(10, 6))
        bars = plt.barh(features, importance, color=self.colors[0])
        plt.title(f'Feature Importance - {model_name.replace("_", " ").title()}')
        plt.xlabel('Importance Score')
        
        # Add value labels
        for bar, value in zip(bars, importance):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{value:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.show()
    
    def plot_prediction_vs_actual(self, y_true: pd.Series, y_pred: np.ndarray, 
                                 model_name: str, save_path: str = None) -> None:
        """Plot predicted vs actual values.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            model_name: Name of the model.
            save_path: Optional path to save the plot.
        """
        plt.figure(figsize=(8, 8))
        plt.scatter(y_true, y_pred, alpha=0.6, color=self.colors[0])
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
        
        plt.xlabel('Actual Performance Score')
        plt.ylabel('Predicted Performance Score')
        plt.title(f'Predicted vs Actual - {model_name.replace("_", " ").title()}')
        
        # Calculate R²
        r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2
        plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Prediction vs actual plot saved to {save_path}")
        
        plt.show()
    
    def create_interactive_dashboard(self, df: pd.DataFrame, 
                                  results: Dict[str, Dict[str, float]]) -> go.Figure:
        """Create an interactive dashboard with multiple plots.
        
        Args:
            df: DataFrame with student data.
            results: Dictionary with model results.
            
        Returns:
            Plotly figure with dashboard.
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance Distribution', 'Feature Correlations',
                          'Model Performance', 'Study Time vs Performance'),
            specs=[[{"type": "histogram"}, {"type": "heatmap"}],
                   [{"type": "bar"}, {"type": "scatter"}]]
        )
        
        # Performance distribution
        fig.add_trace(
            go.Histogram(x=df['performance_score'], name='Performance Score',
                        marker_color=self.colors[0]),
            row=1, col=1
        )
        
        # Feature correlations (simplified)
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        fig.add_trace(
            go.Heatmap(z=corr_matrix.values,
                      x=corr_matrix.columns,
                      y=corr_matrix.columns,
                      colorscale='RdBu',
                      zmid=0),
            row=1, col=2
        )
        
        # Model performance
        models = list(results.keys())
        rmse_values = [results[model]['rmse'] for model in models]
        
        fig.add_trace(
            go.Bar(x=models, y=rmse_values, name='RMSE',
                  marker_color=self.colors[1]),
            row=2, col=1
        )
        
        # Study time vs performance
        fig.add_trace(
            go.Scatter(x=df['study_time'], y=df['performance_score'],
                      mode='markers', name='Students',
                      marker=dict(color=self.colors[2], opacity=0.6)),
            row=2, col=2
        )
        
        fig.update_layout(height=800, showlegend=False,
                         title_text="Student Performance Prediction Dashboard")
        
        return fig
