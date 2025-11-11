# 🧠 Customer Churn Prediction using Machine Learning


## 📘 Overview
This project predicts **customer churn** — identifying which customers are likely to discontinue a service — using **machine learning models**.  
The insights can help organizations enhance **customer retention strategies** and optimize marketing efforts.

---

## 🔍 Problem Statement
Customer churn affects business revenue significantly.  
The goal of this project is to:
- Identify key factors influencing churn  
- Build an ML model to predict churn probability  
- Provide actionable insights to retain customers

---

## 🧭 Project Workflow
1. **Data Collection** – Load and inspect the dataset.  
2. **Exploratory Data Analysis (EDA)** – Understand data distribution, correlation, and churn patterns.  
3. **Data Preprocessing** – Handle missing values, encode categorical variables, and scale features.  
4. **Model Training** – Train multiple models (Logistic Regression, Random Forest, XGBoost).  
5. **Evaluation** – Assess model performance using metrics like Accuracy, F1-Score, and ROC-AUC.  
6. **Prediction** – Predict churn for new customer data.

---

## 🧩 Dataset Description
The dataset includes information about customers’ demographics, service subscriptions, and payment details.  

| Feature | Description |
|----------|-------------|
| `CustomerID` | Unique identifier for each customer |
| `Gender` | Male/Female |
| `Tenure` | Number of months the customer has stayed |
| `MonthlyCharges` | Amount charged per month |
| `TotalCharges` | Total amount billed |
| `Churn` | Target variable – Yes (1) or No (0) |

---

## 🤖 Models Implemented
- Logistic Regression  
- Decision Tree Classifier  
- Random Forest Classifier  
- XGBoost Classifier  
- Support Vector Machine (SVM)

---

## 📊 Model Evaluation Metrics
| Metric | Description |
|---------|--------------|
| **Accuracy** | Percentage of correctly predicted labels |
| **Precision** | Ratio of correctly predicted positives |
| **Recall** | Ability to find all positive samples |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **ROC-AUC** | Model’s ability to distinguish between classes |

> 🏆 **Best Model:** XGBoost achieved the highest accuracy and ROC-AUC score, showing excellent performance in predicting churn.

---

## ⚙️ Installation
Clone the repository and install required dependencies:
```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt


### 👨‍💻 Author: Sanket Kumar  
📧 Email: sanketsv11@gmail.com  
🎓 MCA – Artificial Intelligence & Machine Learning  
💡 Passionate about AI, Machine Learning, and building data-driven solutions to real-world problems.