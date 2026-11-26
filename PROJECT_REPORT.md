# Student Performance Prediction Using Machine Learning

**Subject:** Artificial Intelligence Applications (AIA)  
**Project:** Student Performance Prediction  
**Student:** ____________________  
**Roll Number:** ____________________

## 1. Introduction
I developed a supervised machine learning project to predict a student's final academic grade using study habits, attendance, previous academic performance and student-support information. Since the output is a numerical grade, I treated this as a regression problem.

## 2. Dataset
The project includes 1000 student records and 16 input features. The target variable is `final_grade`, measured on a scale from 0 to 20. The dataset is a simulated educational dataset created reproducibly for this project; it is not the original UCI/Kaggle Student Performance dataset. It includes academic, demographic, attendance and support-related variables, and the complete CSV is included in the project.

## 3. Data analysis and preprocessing
I inspected the dataset shape, data types, descriptive statistics, missing values, duplicates and feature correlations. I removed 5 duplicate records. Numeric missing values are replaced with the median and categorical missing values with the most frequent category. I encoded categorical variables using one-hot encoding and standardized numerical features. The preprocessing steps are fitted within a pipeline using only training data to reduce data leakage.

## 4. Model selection
I compared four regression algorithms:
- **Linear Regression:** baseline model for estimating a linear relationship.
- **Random Forest:** combines multiple decision trees and learns nonlinear patterns.
- **Gradient Boosting:** builds trees sequentially to reduce prediction errors.
- **Extra Trees:** averages randomized decision trees to improve generalisation.

These models are suitable for tabular student information containing both numerical and categorical features.

## 5. Training and testing
I divided the data into 80% training and 20% testing sets using `random_state=42`. This produced 800 training records and 200 testing records. All four algorithms were trained with the same preprocessing pipeline.

## 6. Evaluation metrics
I used Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and R-squared (R²). MAE represents average absolute grade error, RMSE penalizes larger errors more heavily, and R² measures the proportion of grade variation explained by the model.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.495 | 1.911 | 0.5679 |
| Gradient Boosting | 1.565 | 1.983 | 0.5347 |
| Random Forest | 1.656 | 2.051 | 0.5021 |
| Extra Trees | 1.701 | 2.133 | 0.4615 |

The best model on the held-out test set is **Linear Regression**, with MAE 1.495, RMSE 1.911, and R² 0.5679. These are actual calculated results from the included dataset and fixed test split.

## 7. Results and discussion
The model comparison shows how each algorithm performs on unseen test records. The actual-versus-predicted chart helps assess how closely the estimates follow the ideal prediction line. Previous academic grade, study time and attendance are meaningful inputs in this simulated dataset. Prediction errors remain because student performance is influenced by many factors not captured by the available columns.

## 8. Conclusion
I completed the student performance prediction workflow, including data inspection, duplicate removal, missing-value handling, categorical encoding, scaling, train-test splitting, model training, model comparison and evaluation. The best-performing model is saved in the `models` folder, while predictions, evaluation results and visualisations are saved in `outputs`.

## 9. References
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Pandas documentation: https://pandas.pydata.org/docs/
- Cortez, P. and Silva, A. (2008). Using data mining to predict secondary school student performance. (The present project uses a simulated dataset, not their original data.)
