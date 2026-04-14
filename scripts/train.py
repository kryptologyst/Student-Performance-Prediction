"""Main training script for student performance prediction."""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
import yaml
from typing import Dict, Any
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import generate_student_data, preprocess_data, split_data, set_random_seeds
from src.models import StudentPerformancePredictor
from src.visualization import StudentPerformanceVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file.
        
    Returns:
        Configuration dictionary.
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except FileNotFoundError:
        logger.warning(f"Config file {config_path} not found, using defaults")
        return {
            'data': {'n_samples': 1000, 'seed': 42},
            'model': {'random_state': 42},
            'training': {'test_size': 0.2, 'val_size': 0.1}
        }


def main():
    """Main training pipeline."""
    logger.info("Starting Student Performance Prediction Pipeline")
    
    # Load configuration
    config = load_config()
    
    # Set random seeds for reproducibility
    set_random_seeds(config['data']['seed'])
    
    # Generate synthetic data
    logger.info("Generating synthetic student data...")
    df = generate_student_data(
        n_samples=config['data']['n_samples'],
        seed=config['data']['seed']
    )
    
    # Save raw data
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    df.to_csv(data_dir / "raw_student_data.csv", index=False)
    logger.info(f"Raw data saved to {data_dir / 'raw_student_data.csv'}")
    
    # Preprocess data
    logger.info("Preprocessing data...")
    X, y, scaler = preprocess_data(df)
    
    # Split data
    logger.info("Splitting data...")
    splits = split_data(
        X, y,
        test_size=config['training']['test_size'],
        val_size=config['training']['val_size'],
        random_state=config['data']['seed']
    )
    
    # Initialize predictor
    logger.info("Initializing models...")
    predictor = StudentPerformancePredictor(random_state=config['model']['random_state'])
    
    # Train models
    logger.info("Training models...")
    val_results = predictor.train_models(
        splits['X_train'], splits['y_train'],
        splits['X_val'], splits['y_val']
    )
    
    # Evaluate on test set
    logger.info("Evaluating models on test set...")
    test_results = predictor.evaluate_models(splits['X_test'], splits['y_test'])
    
    # Create leaderboard
    leaderboard = predictor.get_model_leaderboard(test_results)
    logger.info("Model Leaderboard:")
    logger.info(f"\n{leaderboard.to_string(index=False)}")
    
    # Save results
    assets_dir = Path("assets")
    assets_dir.mkdir(exist_ok=True)
    
    leaderboard.to_csv(assets_dir / "model_leaderboard.csv", index=False)
    
    # Save test results
    test_results_df = pd.DataFrame(test_results).T
    test_results_df.to_csv(assets_dir / "test_results.csv")
    
    # Initialize visualizer
    visualizer = StudentPerformanceVisualizer()
    
    # Create visualizations
    logger.info("Creating visualizations...")
    
    # Feature distributions
    visualizer.plot_feature_distributions(df, save_path=assets_dir / "feature_distributions.png")
    
    # Correlation matrix
    visualizer.plot_correlation_matrix(df, save_path=assets_dir / "correlation_matrix.png")
    
    # Model performance comparison
    visualizer.plot_model_performance(test_results, save_path=assets_dir / "model_performance.png")
    
    # Feature importance for best model
    best_model = leaderboard.iloc[0]['Model']
    feature_importance = predictor.get_feature_importance(best_model)
    if feature_importance:
        visualizer.plot_feature_importance(
            feature_importance, best_model,
            save_path=assets_dir / f"feature_importance_{best_model}.png"
        )
    
    # Prediction vs actual for best model
    y_pred_best = predictor.predict_student_performance(splits['X_test'], best_model)
    visualizer.plot_prediction_vs_actual(
        splits['y_test'], y_pred_best, best_model,
        save_path=assets_dir / f"prediction_vs_actual_{best_model}.png"
    )
    
    # Create interactive dashboard
    dashboard = visualizer.create_interactive_dashboard(df, test_results)
    dashboard.write_html(assets_dir / "interactive_dashboard.html")
    
    logger.info("Training pipeline completed successfully!")
    logger.info(f"Best model: {best_model}")
    logger.info(f"Test RMSE: {test_results[best_model]['rmse']:.2f}")
    logger.info(f"Test R²: {test_results[best_model]['r2']:.3f}")
    
    # Sample predictions
    logger.info("\nSample predictions on test set:")
    sample_indices = np.random.choice(len(splits['X_test']), 5, replace=False)
    sample_predictions = predictor.predict_student_performance(
        splits['X_test'].iloc[sample_indices], best_model
    )
    
    for i, idx in enumerate(sample_indices):
        actual = splits['y_test'].iloc[idx]
        predicted = sample_predictions[i]
        logger.info(f"Student {i+1}: Predicted={predicted:.1f}, Actual={actual:.1f}, Error={abs(predicted-actual):.1f}")


if __name__ == "__main__":
    main()
