# ML-Autopilot
🤖 ML AutoPilot – Automated Machine Learning Platform
ML AutoPilot is an interactive web-based machine learning automation platform built using Python and Streamlit. It simplifies the machine learning workflow by automating data analysis, preprocessing, model training, model comparison, hyperparameter tuning, and evaluation.

🚀 Features
Dataset Upload: Upload CSV files and load demo datasets.
Dataset Overview: View dataset shape, preview, information, statistical summary, and missing values.
Exploratory Data Analysis: Generate histograms, box plots, scatter plots, and correlation heatmaps.
Data Cleaning: Handle missing values and remove duplicate records.
Data Preprocessing: Apply StandardScaler, MinMaxScaler, RobustScaler, and OneHotEncoder.
Train-Test Split: Select target column, task type, test size, and random state.
Model Selection: Train and compare multiple classification and regression algorithms.
Cross-Validation: Compare model performance using cross-validation scores.
Hyperparameter Optimization: Improve model performance using GridSearchCV.
Model Evaluation: Evaluate models using appropriate classification and regression metrics.
Download Results: Download trained models, prediction results, and cleaned datasets.


🧠 Machine Learning Algorithms
Classification
Logistic Regression
Decision Tree Classifier
Random Forest Classifier
K-Nearest Neighbors (KNN)
Support Vector Classifier (SVC)
Regression
Linear Regression
Decision Tree Regressor
Random Forest Regressor
K-Nearest Neighbors Regressor
Support Vector Regressor (SVR)


📊 Model Evaluation
Classification Metrics
Accuracy
Precision
Recall
F1-Score
Confusion Matrix
Classification Report
Regression Metrics
Mean Absolute Error (MAE)
Mean Squared Error (MSE)
Root Mean Squared Error (RMSE)
R² Score
Actual vs Predicted Plot


🛠️ Technologies Used
Python
Streamlit
Pandas
NumPy
Scikit-learn
Plotly
Matplotlib
Seaborn
Joblib


📂 Project Structure
ML-AutoPilot/
│
├── main.py
├── requirements.txt
└── README.md


⚙️ Installation and Setup
1. Clone the Repository
git clone https://github.com/vakatimahitha152-prog/ML-Autopilot
2. Navigate to the Project Folder
cd ML-AutoPilot
3. Install Dependencies
pip install -r requirements.txt
4. Run the Application
streamlit run main.py


🔄 Project Workflow
Upload or load a demo dataset.
Explore the dataset using EDA visualizations.
Clean missing values and duplicate records.
Preprocess numerical and categorical features.
Select the target column and ML task.
Split the dataset into training and testing sets.
Compare machine learning models.
Optimize model hyperparameters.
Evaluate the selected model.
Download the trained model and prediction results.


🎯 Project Objective
The objective of ML AutoPilot is to simplify the machine learning process by providing an automated platform where users can perform end-to-end machine learning tasks through an easy-to-use interface without writing separate code for each step.
