# ML AutoPilot

ML AutoPilot is a Streamlit-based machine learning automation
application. It guides users through a workflow for exploring a CSV
dataset, cleaning data, preprocessing features, training machine
learning models, optimizing hyperparameters, and downloading results.

## Features

1.  **Upload Dataset** -- Upload a CSV file and view a data preview,
    descriptive statistics, and missing-value summary.
2.  **Exploratory Data Analysis (EDA)** -- Explore numeric
    distributions, categorical values, relationships, and numeric
    correlations.
3.  **Data Cleaning** -- Drop selected columns, remove duplicate rows,
    and handle missing numeric and categorical values.
4.  **Preprocessing** -- Select a target column and problem type, choose
    categorical encoding, and select feature scaling.
5.  **Train-Test Split** -- Configure the test size, random state, and
    optional stratification.
6.  **Model Selection** -- Train a classification or regression model
    and view evaluation metrics.
7.  **Model Optimization** -- Tune model hyperparameters using
    GridSearchCV.
8.  **Results & Download** -- Review metrics and visualizations, then
    download an HTML report, prediction CSV, and trained model file.

## Supported Models

### Classification

-   Logistic Regression
-   Random Forest Classifier
-   Gradient Boosting Classifier
-   Decision Tree Classifier
-   K-Nearest Neighbors (KNN) Classifier

### Regression

-   Linear Regression
-   Random Forest Regressor
-   Gradient Boosting Regressor
-   Decision Tree Regressor
-   K-Nearest Neighbors (KNN) Regressor

## Requirements

The dependencies are listed in `requirements.txt`:

-   Streamlit
-   pandas
-   NumPy
-   scikit-learn
-   Plotly

## Project Files

``` text
project-folder/
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

1.  Install Python 3.

2.  Open a terminal in the project folder.

3.  (Optional) Create and activate a virtual environment.

    **Windows:**

    ``` bash
    python -m venv venv
    venv\Scripts\activate
    ```

    **macOS / Linux:**

    ``` bash
    python3 -m venv venv
    source venv/bin/activate
    ```

4.  Install the required packages:

    ``` bash
    pip install -r requirements.txt
    ```

## Run the Application

Run this command from the project folder:

``` bash
streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open that URL in your
browser to use the application.

## How to Use

1.  Upload a CSV dataset.
2.  Review the dataset preview, statistics, and missing values.
3.  Explore the dataset in the EDA section.
4.  Apply data-cleaning options if required.
5.  Select the target column, problem type, encoding method, and scaling
    method.
6.  Configure and run the train-test split.
7.  Choose a suitable classification or regression algorithm and train
    it.
8.  Optionally run GridSearchCV to optimize hyperparameters.
9.  Review the final model metrics and visualizations.
10. Download the report, predictions, or model from the Results &
    Download section.

## Evaluation Metrics

For classification, the application displays: - Accuracy - Precision -
Recall - F1 Score

For regression, the application displays: - R² Score - Mean Absolute
Error (MAE) - Root Mean Squared Error (RMSE)

## Notes

-   The application accepts CSV datasets.
-   The target column is selected in the Preprocessing step.
-   The problem type can be selected as classification or regression.
-   The application uses the selected model's default or configured
    parameters and offers GridSearchCV optimization.
-   Review your dataset and selected target before training. Model
    performance depends on data quality, feature selection, and the
    suitability of the chosen algorithm.
