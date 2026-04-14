"""Tests for student performance prediction system."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch

from src.data import generate_student_data, preprocess_data, split_data, set_random_seeds
from src.models import StudentPerformancePredictor
from src.visualization import StudentPerformanceVisualizer


class TestDataGeneration:
    """Test data generation functions."""
    
    def test_generate_student_data(self):
        """Test student data generation."""
        df = generate_student_data(n_samples=100, seed=42)
        
        assert len(df) == 100
        assert 'performance_score' in df.columns
        assert len(df.columns) >= 8  # At least 8 features
        
        # Check data types
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        assert len(numeric_cols) >= 6
        
        # Check performance score is reasonable
        assert df['performance_score'].min() > 0
        assert df['performance_score'].max() < 200
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        df = generate_student_data(n_samples=50, seed=42)
        X, y, scaler = preprocess_data(df)
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert len(X.columns) >= 6  # After encoding categorical variables
    
    def test_split_data(self):
        """Test data splitting."""
        df = generate_student_data(n_samples=100, seed=42)
        X, y, _ = preprocess_data(df)
        splits = split_data(X, y, test_size=0.2, val_size=0.1)
        
        assert 'X_train' in splits
        assert 'X_val' in splits
        assert 'X_test' in splits
        assert 'y_train' in splits
        assert 'y_val' in splits
        assert 'y_test' in splits
        
        # Check split sizes are approximately correct
        total_samples = len(X)
        assert len(splits['X_test']) == int(total_samples * 0.2)
        assert len(splits['X_val']) == int(total_samples * 0.1)
        assert len(splits['X_train']) == total_samples - len(splits['X_test']) - len(splits['X_val'])


class TestModels:
    """Test model functionality."""
    
    def test_predictor_initialization(self):
        """Test predictor initialization."""
        predictor = StudentPerformancePredictor(random_state=42)
        
        assert len(predictor.models) == 7
        assert 'linear_regression' in predictor.models
        assert 'random_forest' in predictor.models
        assert 'gradient_boosting' in predictor.models
    
    def test_model_training(self):
        """Test model training."""
        # Generate small dataset for testing
        df = generate_student_data(n_samples=100, seed=42)
        X, y, _ = preprocess_data(df)
        splits = split_data(X, y, test_size=0.3, val_size=0.2)
        
        predictor = StudentPerformancePredictor(random_state=42)
        val_results = predictor.train_models(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val']
        )
        
        assert len(val_results) == 7
        assert len(predictor.trained_models) == 7
        
        # Check that all models have reasonable metrics
        for model_name, metrics in val_results.items():
            assert 'rmse' in metrics
            assert 'mae' in metrics
            assert 'r2' in metrics
            assert metrics['rmse'] > 0
            assert metrics['r2'] <= 1.0
    
    def test_model_evaluation(self):
        """Test model evaluation."""
        df = generate_student_data(n_samples=100, seed=42)
        X, y, _ = preprocess_data(df)
        splits = split_data(X, y, test_size=0.3, val_size=0.2)
        
        predictor = StudentPerformancePredictor(random_state=42)
        predictor.train_models(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val']
        )
        
        test_results = predictor.evaluate_models(splits['X_test'], splits['y_test'])
        
        assert len(test_results) == 7
        for model_name, metrics in test_results.items():
            assert 'rmse' in metrics
            assert 'mae' in metrics
            assert 'r2' in metrics
    
    def test_prediction(self):
        """Test making predictions."""
        df = generate_student_data(n_samples=100, seed=42)
        X, y, _ = preprocess_data(df)
        splits = split_data(X, y, test_size=0.3, val_size=0.2)
        
        predictor = StudentPerformancePredictor(random_state=42)
        predictor.train_models(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val']
        )
        
        # Test prediction on a single sample
        sample = splits['X_test'].iloc[:1]
        prediction = predictor.predict_student_performance(sample, 'gradient_boosting')
        
        assert len(prediction) == 1
        assert isinstance(prediction[0], (int, float))
    
    def test_leaderboard(self):
        """Test leaderboard creation."""
        df = generate_student_data(n_samples=100, seed=42)
        X, y, _ = preprocess_data(df)
        splits = split_data(X, y, test_size=0.3, val_size=0.2)
        
        predictor = StudentPerformancePredictor(random_state=42)
        predictor.train_models(
            splits['X_train'], splits['y_train'],
            splits['X_val'], splits['y_val']
        )
        
        test_results = predictor.evaluate_models(splits['X_test'], splits['y_test'])
        leaderboard = predictor.get_model_leaderboard(test_results)
        
        assert isinstance(leaderboard, pd.DataFrame)
        assert len(leaderboard) == 7
        assert 'Rank' in leaderboard.columns
        assert 'Model' in leaderboard.columns
        assert 'RMSE' in leaderboard.columns
        
        # Check that ranking is correct (lowest RMSE first)
        rmse_values = leaderboard['RMSE'].values
        assert all(rmse_values[i] <= rmse_values[i+1] for i in range(len(rmse_values)-1))


class TestVisualization:
    """Test visualization functionality."""
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        visualizer = StudentPerformanceVisualizer()
        assert visualizer.colors is not None
        assert len(visualizer.colors) > 0
    
    def test_feature_importance_plot(self):
        """Test feature importance plotting."""
        visualizer = StudentPerformanceVisualizer()
        
        # Mock feature importance data
        importance_dict = {
            'study_time': 0.3,
            'previous_grades': 0.25,
            'parental_involvement': 0.2,
            'school_quality_score': 0.15,
            'sleep_hours': 0.1
        }
        
        # This should not raise an exception
        visualizer.plot_feature_importance(importance_dict, 'test_model')


if __name__ == "__main__":
    pytest.main([__file__])
