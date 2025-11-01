"""
Breast Cancer Prediction using Machine Learning
Author: Akinade Boluwatife Comfort
Description: ML model for predicting breast cancer using sklearn's breast cancer dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')


def load_and_explore_data():
    """Load breast cancer dataset and perform exploratory data analysis"""
    # Load dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')

    print("=" * 80)
    print("BREAST CANCER PREDICTION MODEL")
    print("=" * 80)
    print("\nDataset Information:")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    print(f"\nTarget distribution:")
    print(f"Malignant (0): {(y == 0).sum()} ({(y == 0).sum() / len(y) * 100:.2f}%)")
    print(f"Benign (1): {(y == 1).sum()} ({(y == 1).sum() / len(y) * 100:.2f}%)")
    print(f"\nFeature names:\n{list(data.feature_names)[:10]}... (showing first 10)")

    return X, y, data


def preprocess_data(X, y, test_size=0.2, random_state=42):
    """Split and scale the data"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\nData split:")
    print(f"Training set: {X_train_scaled.shape[0]} samples")
    print(f"Test set: {X_test_scaled.shape[0]} samples")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple ML models and compare their performance"""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=10000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(probability=True, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }

    results = {}

    print("\n" + "=" * 80)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 80)

    for name, model in models.items():
        print(f"\n{name}:")
        print("-" * 40)

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5)

        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print(f"ROC AUC:   {roc_auc:.4f}")
        print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return results


def hyperparameter_tuning(X_train, y_train):
    """Perform hyperparameter tuning for Random Forest"""
    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING (Random Forest)")
    print("=" * 80)

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def plot_results(results, y_test):
    """Create visualizations of model performance"""
    # Set style
    sns.set_style("whitegrid")

    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Model comparison bar chart
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(results.keys())

    x = np.arange(len(model_names))
    width = 0.2

    for idx, metric in enumerate(metrics):
        values = [results[model][metric] for model in model_names]
        axes[0, 0].bar(x + idx * width, values, width, label=metric.capitalize())

    axes[0, 0].set_xlabel('Models')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Model Performance Comparison')
    axes[0, 0].set_xticks(x + width * 1.5)
    axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].set_ylim([0.8, 1.0])

    # 2. ROC Curves
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        axes[0, 1].plot(fpr, tpr, label=f"{name} (AUC = {result['roc_auc']:.3f})")

    axes[0, 1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curves')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Confusion Matrix for best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
    axes[1, 0].set_xlabel('Predicted Label')
    axes[1, 0].set_ylabel('True Label')
    axes[1, 0].set_title(f'Confusion Matrix - {best_model_name}')

    # 4. Feature importance (for Random Forest)
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        feature_importance = pd.DataFrame({
            'feature': load_breast_cancer().feature_names,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)

        axes[1, 1].barh(range(len(feature_importance)), feature_importance['importance'])
        axes[1, 1].set_yticks(range(len(feature_importance)))
        axes[1, 1].set_yticklabels(feature_importance['feature'])
        axes[1, 1].set_xlabel('Importance')
        axes[1, 1].set_title('Top 10 Feature Importances (Random Forest)')
        axes[1, 1].invert_yaxis()

    plt.tight_layout()
    plt.savefig('breast_cancer_prediction_results.png', dpi=300, bbox_inches='tight')
    print("\n✓ Results visualization saved as 'breast_cancer_prediction_results.png'")

    return fig


def generate_report(results, y_test):
    """Generate a detailed classification report"""
    print("\n" + "=" * 80)
    print("DETAILED CLASSIFICATION REPORT")
    print("=" * 80)

    best_model_name = max(results.keys(), key=lambda x: results[x]['f1'])
    best_result = results[best_model_name]

    print(f"\nBest Model: {best_model_name}")
    print(f"Overall Accuracy: {best_result['accuracy']:.4f}")
    print("\nDetailed Classification Report:")
    print(classification_report(
        y_test,
        best_result['y_pred'],
        target_names=['Malignant', 'Benign']
    ))

    return best_model_name, best_result['model']


def main():
    """Main execution function"""
    # Load and explore data
    X, y, data = load_and_explore_data()

    # Preprocess data
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    # Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

    # Hyperparameter tuning
    best_rf_model = hyperparameter_tuning(X_train, y_train)

    # Evaluate tuned model
    y_pred_tuned = best_rf_model.predict(X_test)
    accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
    print(f"\nTuned Random Forest Test Accuracy: {accuracy_tuned:.4f}")

    # Plot results
    plot_results(results, y_test)

    # Generate report
    best_model_name, best_model = generate_report(results, y_test)

    print("\n" + "=" * 80)
    print("PROJECT COMPLETE")
    print("=" * 80)
    print("\nKey Findings:")
    print(f"• Best performing model: {best_model_name}")
    print(f"• Accuracy achieved: {results[best_model_name]['accuracy']:.2%}")
    print(f"• This model can effectively predict breast cancer with high accuracy")
    print(f"• Feature importance analysis helps identify key diagnostic indicators")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
