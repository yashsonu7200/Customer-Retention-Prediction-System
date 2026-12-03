
# Customer Retention Prediction System Using Machine Learning

## Project Overview
The Customer Retention Prediction System is a Machine Learning based web application that predicts whether a telecom customer is likely to leave a company (customer churn).

The system helps businesses identify customers at risk and take steps to improve customer retention.

## Project Objectives
- Predict customer churn using Machine Learning.
- Identify high-risk customers.
- Calculate churn probability.
- Provide customer retention recommendations.
- Analyze customer data through an interactive dashboard.
- Support bulk customer prediction using CSV files.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Flask
- Matplotlib
- Seaborn
- HTML and CSS
- Joblib

## Machine Learning Algorithm
Two algorithms were evaluated:
1. Logistic Regression
2. Random Forest

Logistic Regression was selected as the best-performing model based on the evaluation results.

## Model Performance

| Algorithm | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 80.38% | 0.8359 |
| Random Forest | 76.76% | 0.8146 |

## Main Features
1. Individual Customer Churn Prediction
2. Churn Probability Estimation
3. Low, Medium and High Risk Classification
4. Customer Retention Recommendations
5. Customer Analytics Dashboard
6. Bulk Prediction Using CSV Upload
7. Downloadable Prediction Report
8. Project Documentation
9. About Developer Page

## Project Structure
```text
CustomerRetentionAI/
├── data/
├── models/
├── notebooks/
├── templates/
├── static/
├── app.py
├── train_model.py
├── preprocess.py
├── check_data.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the Repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open Project Folder
```bash
cd CustomerRetentionAI
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Flask Application
```bash
python app.py
```

### 5. Open in Browser
```text
http://127.0.0.1:5000/
```

## Dataset
The project uses the Telco Customer Churn dataset for training and evaluation.

## Future Improvements
- Advanced customer segmentation.
- More detailed customer risk analysis.
- Improved dashboard visualizations.
- Additional machine learning models.

## Developer
**Yash Kumar Srivastava**

B.Tech Computer Science and Engineering  
Specialization: Artificial Intelligence

GitHub: https://github.com/yashsonu7200

LinkedIn: https://www.linkedin.com/in/yash-kumar-srivastava-841002339/

## Development Note
The website design and development were carried out collaboratively with a friend, with AI-assisted support for selected development tasks.

