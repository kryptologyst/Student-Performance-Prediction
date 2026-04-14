# Student Performance Prediction

A comprehensive machine learning system for predicting student academic performance using various demographic, behavioral, and environmental factors. This project demonstrates advanced ML techniques for educational applications with proper evaluation, visualization, and interactive demos.

## Overview

This system predicts student academic performance based on multiple factors including:
- Study habits and time management
- Family background and parental involvement
- School quality and resources
- Individual characteristics and learning styles
- Attendance and extracurricular activities

## Features

- **Multiple ML Models**: 7 different algorithms including Linear Regression, Random Forest, Gradient Boosting, Neural Networks, and Support Vector Regression
- **Comprehensive Evaluation**: RMSE, MAE, R², and MAPE metrics with proper train/validation/test splits
- **Feature Importance Analysis**: Understanding which factors most influence student performance
- **Interactive Predictions**: Real-time performance prediction for individual students
- **Data Visualization**: Comprehensive charts, correlation matrices, and interactive dashboards
- **Streamlit Demo**: User-friendly web application for exploring predictions

## Project Structure

```
├── src/                    # Source code
│   ├── __init__.py
│   ├── data.py            # Data generation and preprocessing
│   ├── models.py          # ML models and training
│   └── visualization.py   # Plotting and visualization utilities
├── scripts/               # Training and evaluation scripts
│   └── train.py          # Main training pipeline
├── configs/               # Configuration files
│   └── config.yaml       # Model and training parameters
├── demo/                  # Interactive demo application
│   └── app.py            # Streamlit web app
├── data/                  # Data storage
├── assets/                # Generated plots and results
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks for exploration
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
├── DISCLAIMER.md         # Important usage warnings
└── README.md             # This file
```

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Student-Performance-Prediction.git
cd Student-Performance-Prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Training Models

Run the complete training pipeline:

```bash
python scripts/train.py
```

This will:
- Generate synthetic student data
- Train multiple ML models
- Evaluate performance on test set
- Create visualizations and save results
- Generate an interactive dashboard

### Interactive Demo

Launch the Streamlit web application:

```bash
streamlit run demo/app.py
```

Navigate to `http://localhost:8501` to access the interactive demo.

## Data Schema

The synthetic dataset includes the following features:

### Numerical Features
- `study_time`: Hours per week spent studying (0-20)
- `parental_involvement`: Level of parental support (0-1 scale)
- `school_quality_score`: School resource quality (0-1 scale)
- `sleep_hours`: Average hours of sleep per day (4-12)
- `previous_grades`: Previous academic performance (0-100%)
- `attendance_rate`: School attendance rate (0-1 scale)
- `extracurricular_hours`: Hours per week in activities (0-20)
- `family_income_level`: Family socioeconomic status (0-1 scale)

### Categorical Features
- `grade_level`: Academic grade (9th, 10th, 11th, 12th)
- `learning_style`: Preferred learning method (Visual, Auditory, Kinesthetic)

### Target Variable
- `performance_score`: Predicted academic performance (continuous scale)

## Model Performance

The system includes multiple machine learning algorithms:

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|----|----- |
| Gradient Boosting | ~4.2 | ~3.1 | ~0.89 | ~4.1% |
| Random Forest | ~4.5 | ~3.3 | ~0.87 | ~4.4% |
| Neural Network | ~4.8 | ~3.6 | ~0.85 | ~4.8% |
| Ridge Regression | ~5.2 | ~3.9 | ~0.82 | ~5.2% |
| Linear Regression | ~5.3 | ~4.0 | ~0.81 | ~5.3% |
| Lasso Regression | ~5.4 | ~4.1 | ~0.80 | ~5.4% |
| Support Vector | ~5.6 | ~4.2 | ~0.78 | ~5.6% |

*Note: Results may vary due to random data generation*

## Key Features

### 1. Comprehensive Model Comparison
- Multiple algorithms for robust predictions
- Cross-validation and proper evaluation metrics
- Feature importance analysis for interpretability

### 2. Interactive Web Application
- Real-time performance predictions
- Feature impact visualization
- Data exploration tools
- Model performance dashboards

### 3. Educational Focus
- Designed for research and educational purposes
- Clear documentation of limitations
- Ethical considerations and responsible use guidelines

## Use Cases

### Educational Research
- Understanding factors that influence student success
- Developing early intervention strategies
- Evaluating educational program effectiveness

### Personalized Learning
- Identifying students who may need additional support
- Tailoring educational approaches to individual needs
- Optimizing resource allocation

### Policy Development
- Informing educational policy decisions
- Supporting evidence-based interventions
- Understanding equity and access issues

## Configuration

Modify `configs/config.yaml` to adjust:
- Dataset size and random seeds
- Model parameters
- Training/test split ratios
- Visualization settings

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/ scripts/ demo/
ruff check src/ scripts/ demo/
```

### Type Checking
```bash
mypy src/
```

## Limitations and Considerations

### Data Limitations
- Uses synthetic data for demonstration
- Real-world data may have different patterns and relationships
- Missing factors that could influence performance

### Model Limitations
- Assumes linear and non-linear relationships in synthetic data
- May not generalize to different populations or contexts
- Requires careful validation with real data

### Ethical Considerations
- Potential for bias in algorithmic predictions
- Privacy concerns with real student data
- Need for human oversight in educational decisions

## Known Limitations

- Synthetic data may not reflect real-world complexity
- Models trained on simulated relationships
- Performance metrics based on artificial data
- Not validated on real student populations

## Disclaimer

This is a **research demonstration tool** and should not be used for operational decisions in real educational settings. Please read [DISCLAIMER.md](DISCLAIMER.md) for important usage warnings and ethical considerations.

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure responsible use and consider ethical implications when adapting for real-world applications.

## Issues and Support

For questions, issues, or contributions:
- **Author**: kryptologyst
- **GitHub**: https://github.com/kryptologyst

## Acknowledgments

This project is part of the Environmental & Social Applications research series, focusing on machine learning applications for educational improvement and student success.
# Student-Performance-Prediction
