"""Machine learning models for student performance prediction."""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging

logger = logging.getLogger(__name__)


class StudentPerformancePredictor:
    """Main class for student performance prediction models."""
    
    def __init__(self, random_state: int = 42):
        """Initialize the predictor with various models.
        
        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models = self._initialize_models()
        self.trained_models = {}
        self.feature_importance = {}
        
    def _initialize_models(self) -> Dict[str, Any]:
        """Initialize various ML models for comparison.
        
        Returns:
            Dictionary of initialized models.
        """
        models = {
            'linear_regression': LinearRegression(),
            'ridge_regression': Ridge(alpha=1.0, random_state=self.random_state),
            'lasso_regression': Lasso(alpha=0.1, random_state=self.random_state),
            'random_forest': RandomForestRegressor(
                n_estimators=100, 
                random_state=self.random_state,
                max_depth=10
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=self.random_state
            ),
            'support_vector': SVR(kernel='rbf', C=1.0, gamma='scale'),
            'neural_network': MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=self.random_state
            )
        }
        return models
    
    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                    X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Dict[str, float]]:
        """Train all models and evaluate on validation set.
        
        Args:
            X_train: Training features.
            y_train: Training targets.
            X_val: Validation features.
            y_val: Validation targets.
            
        Returns:
            Dictionary with validation metrics for each model.
        """
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Predict on validation set
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_val, y_pred)
            results[name] = metrics
            
            # Store feature importance for tree-based models
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[name] = dict(
                    zip(X_train.columns, model.feature_importances_)
                )
            
            logger.info(f"{name} - RMSE: {metrics['rmse']:.2f}, MAE: {metrics['mae']:.2f}, R²: {metrics['r2']:.2f}")
        
        return results
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            
        Returns:
            Dictionary of metrics.
        """
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    def evaluate_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict[str, float]]:
        """Evaluate all trained models on test set.
        
        Args:
            X_test: Test features.
            y_test: Test targets.
            
        Returns:
            Dictionary with test metrics for each model.
        """
        results = {}
        
        for name, model in self.trained_models.items():
            y_pred = model.predict(X_test)
            metrics = self._calculate_metrics(y_test, y_pred)
            results[name] = metrics
            
            logger.info(f"{name} Test Results - RMSE: {metrics['rmse']:.2f}, MAE: {metrics['mae']:.2f}, R²: {metrics['r2']:.2f}")
        
        return results
    
    def get_feature_importance(self, model_name: str) -> Dict[str, float]:
        """Get feature importance for a specific model.
        
        Args:
            model_name: Name of the model.
            
        Returns:
            Dictionary of feature importance scores.
        """
        if model_name in self.feature_importance:
            return self.feature_importance[model_name]
        else:
            logger.warning(f"No feature importance available for {model_name}")
            return {}
    
    def predict_student_performance(self, student_features: pd.DataFrame, 
                                  model_name: str = 'gradient_boosting') -> np.ndarray:
        """Predict performance for new students.
        
        Args:
            student_features: Features for new students.
            model_name: Name of model to use for prediction.
            
        Returns:
            Predicted performance scores.
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        return self.trained_models[model_name].predict(student_features)
    
    def get_model_leaderboard(self, test_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """Create a leaderboard of model performance.
        
        Args:
            test_results: Test results for all models.
            
        Returns:
            DataFrame with model rankings.
        """
        leaderboard_data = []
        
        for model_name, metrics in test_results.items():
            leaderboard_data.append({
                'Model': model_name,
                'RMSE': metrics['rmse'],
                'MAE': metrics['mae'],
                'R²': metrics['r2'],
                'MAPE (%)': metrics['mape']
            })
        
        leaderboard = pd.DataFrame(leaderboard_data)
        leaderboard = leaderboard.sort_values('RMSE').reset_index(drop=True)
        leaderboard['Rank'] = range(1, len(leaderboard) + 1)
        
        return leaderboard
