# Netflix Audience Rating Classification

A machine learning project that predicts the audience content rating of Netflix titles using metadata and supervised learning algorithms.

live url: https://netflix-audience-rating.onrender.com 

## Project Overview

This project explores the classification of Netflix content into audience rating categories using metadata such as content type, release year, country, genre, director, and duration.

The project implements and compares two machine learning algorithms:

- Decision Tree Classifier
- Random Forest Classifier

Hyperparameter tuning is performed using GridSearchCV with macro F1-score as the optimization metric. The best-performing model is integrated into a Flask web application for interactive predictions.

## Objectives

- Explore and understand Netflix audience rating categories.
- Clean and preprocess the dataset.
- Perform feature extraction and transformation.
- Train Decision Tree and Random Forest classifiers.
- Optimize model hyperparameters.
- Evaluate model performance using classification metrics.
- Build a web application for rating predictions.

## Dataset

**File:** `data/netflix_titles.csv`

The dataset contains Netflix title metadata, including:

- Type
- Release year
- Country
- Listed-in (genres/categories)
- Director
- Duration
- Rating (target variable)

Rows with missing rating values are removed before training.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Flask
- HTML and CSS

## Machine Learning Workflow

1. Load and explore the dataset.
2. Remove records with missing target ratings.
3. Clean rating labels.
4. Transform text features using TF-IDF.
5. Encode categorical features using One-Hot Encoding.
6. Scale release-year values using StandardScaler.
7. Train Decision Tree and Random Forest classifiers.
8. Perform hyperparameter tuning using GridSearchCV.
9. Evaluate both models on the test dataset.
10. Save the selected model for application use.

### Feature Preprocessing

| Feature | Transformation |
|---|---|
| Country | TF-IDF |
| Director | TF-IDF |
| Genre / Listed-in | TF-IDF |
| Type | One-Hot Encoding |
| Duration | One-Hot Encoding |
| Release Year | StandardScaler |

## Model Evaluation

The models were evaluated using Accuracy, Weighted Precision, Weighted Recall, Weighted F1-score, and Macro F1-score.

### Performance Comparison

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 45.22% | **50.80%** |
| Weighted Precision | 0.4709 | **0.5011** |
| Weighted Recall | 0.4522 | **0.5080** |
| Weighted F1-score | 0.4595 | **0.5034** |
| Macro F1-score | 0.2929 | **0.3273** |

Random Forest achieved the best performance across all five reported metrics and was selected as the final model.

### Evaluation Visualizations

The project includes:

- Rating distribution
- Model performance comparison
- Decision Tree confusion matrix
- Random Forest confusion matrix

These visualizations are available in the `static/` directory.

## Web Application

The trained model is integrated into a Flask application.

The application provides:

- Netflix title search
- Metadata suggestions and autofill
- Audience rating prediction
- Predicted rating display
- Estimated class probability distribution
- Top-five rating probabilities
- Expandable view of all rating categories

Predictions are estimates based on the supplied metadata and trained model. They do not represent official Netflix audience ratings. Displayed class probabilities are model estimates and are not necessarily calibrated confidence scores.

## Project Structure

```text
netflix-audience-rating/
├── app.py
├── train.py
├── README.md
├── requirements.txt
├── model_results.csv
├── data/
│   └── netflix_titles.csv
├── models/
│   └── best_model.pkl
├── static/
│   ├── style.css
│   ├── rating_distribution.png
│   ├── model_comparison.png
│   ├── decision_tree_confusion_matrix.png
│   └── random_forest_confusion_matrix.png
└── templates/
    └── index.html
```

## Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd netflix-audience-rating
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Flask application:

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5001
```

To retrain the models:

```bash
python train.py
```

## Limitations

- The dataset contains imbalanced audience rating categories.
- Rare rating categories may have limited training examples.
- Predictions depend on the metadata supplied to the model.
- The model provides estimated classifications rather than official Netflix ratings.

## Conclusion

This project demonstrates an end-to-end machine learning workflow, from dataset preprocessing and feature engineering to model training, hyperparameter optimization, evaluation, and Flask deployment.

Random Forest was selected as the final model based on its performance across the reported evaluation metrics.

---

**Project:** Netflix Audience Rating Classification  
**Task:** Task 3 – Machine Learning Internship Project
