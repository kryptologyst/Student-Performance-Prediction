"""Data generation and preprocessing utilities for student performance prediction."""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed}")


def generate_student_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic student performance dataset.
    
    Args:
        n_samples: Number of student records to generate.
        seed: Random seed for reproducibility.
        
    Returns:
        DataFrame with student features and performance scores.
    """
    set_random_seeds(seed)
    
    # Generate student features
    data = {
        'study_time': np.random.normal(4, 2, n_samples),  # hours/week
        'parental_involvement': np.random.uniform(0, 1, n_samples),  # 0-1 scale
        'school_quality_score': np.random.uniform(0, 1, n_samples),  # 0-1 scale
        'sleep_hours': np.random.normal(7, 1.5, n_samples),  # hours/day
        'previous_grades': np.random.normal(75, 10, n_samples),  # percentage
        'attendance_rate': np.random.uniform(0.7, 1.0, n_samples),  # 0-1 scale
        'extracurricular_hours': np.random.exponential(2, n_samples),  # hours/week
        'family_income_level': np.random.uniform(0, 1, n_samples),  # 0-1 scale
    }
    
    df = pd.DataFrame(data)
    
    # Generate performance score with realistic relationships
    performance_score = (
        0.35 * df['previous_grades'] +
        0.25 * df['study_time'] * 10 +
        0.15 * df['parental_involvement'] * 20 +
        0.10 * df['school_quality_score'] * 30 +
        0.08 * df['attendance_rate'] * 15 +
        0.05 * df['sleep_hours'] * 2 +
        0.02 * df['extracurricular_hours'] * 3 +
        np.random.normal(0, 5, n_samples)  # noise
    )
    
    df['performance_score'] = performance_score
    
    # Add categorical features
    df['grade_level'] = np.random.choice(['9th', '10th', '11th', '12th'], n_samples)
    df['learning_style'] = np.random.choice(['Visual', 'Auditory', 'Kinesthetic'], n_samples)
    
    logger.info(f"Generated dataset with {n_samples} students and {len(df.columns)} features")
    return df


def preprocess_data(df: pd.DataFrame, target_col: str = 'performance_score') -> Tuple[pd.DataFrame, pd.Series, StandardScaler]:
    """Preprocess student data for machine learning.
    
    Args:
        df: Input DataFrame with student data.
        target_col: Name of target column.
        
    Returns:
        Tuple of (features_df, target_series, scaler).
    """
    # Separate features and target
    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Handle categorical variables
    categorical_cols = X.select_dtypes(include=['object']).columns
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_encoded),
        columns=X_encoded.columns,
        index=X_encoded.index
    )
    
    logger.info(f"Preprocessed data: {X_scaled.shape[1]} features, {len(y)} samples")
    return X_scaled, y, scaler


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, 
               val_size: float = 0.1, random_state: int = 42) -> Dict[str, Any]:
    """Split data into train, validation, and test sets.
    
    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of data for test set.
        val_size: Proportion of training data for validation set.
        random_state: Random seed.
        
    Returns:
        Dictionary with train/val/test splits.
    """
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: train vs val
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size/(1-test_size), random_state=random_state
    )
    
    splits = {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test
    }
    
    logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    return splits
