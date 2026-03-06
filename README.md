# 🩺 Diabetes Risk Prediction using Machine Learning

This project predicts the **risk of diabetes** using machine learning based on medical attributes.

The system is built using **Python, Scikit-learn, and Streamlit** and provides an interactive interface for predicting diabetes risk.

---

## 🚀 Project Features

* Data preprocessing and cleaning
* Handling missing values
* Feature engineering
* SMOTE for class imbalance
* Machine learning model training
* Hyperparameter tuning using GridSearchCV
* Model evaluation with:

  * Accuracy
  * Confusion Matrix
  * Classification Report
  * ROC Curve
* Feature importance visualization
* Interactive prediction interface using **Streamlit**

---

## 📊 Dataset

Dataset used: **PIMA Indians Diabetes Dataset**

Features include:

* Pregnancies
* Glucose Level
* Blood Pressure
* Skin Thickness
* Insulin Level
* BMI
* Diabetes Pedigree Function
* Age

Target Variable:

```
Outcome
0 → No Diabetes
1 → Diabetes
```

Note: The dataset contains medical records of **female patients**, therefore predictions are most reliable for female individuals.

---

## 🧠 Machine Learning Pipeline

1. Data Cleaning
2. Missing Value Handling
3. Feature Engineering
4. Train-Test Split
5. Standardization
6. SMOTE Oversampling
7. Model Training
8. Hyperparameter Tuning
9. Model Evaluation
10. Deployment with Streamlit

---

## 📈 Model Performance

Best Model: **Random Forest Classifier**

Accuracy: **~78%**

Cross Validation Accuracy: **~82%**

Evaluation Metrics:

* Precision
* Recall
* F1 Score
* ROC Curve

---

## 💻 Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn
* Matplotlib
* Seaborn
* Streamlit
* Joblib

---

## ▶️ Run the Project

Install dependencies:

```
pip install -r requirements.txt
```

Run the Streamlit app:

```
streamlit run app.py
```

---

## 📌 Future Improvements

* Add gender-aware dataset
* Improve model accuracy using advanced ML models
* Deploy the app on cloud platforms
* Integrate explainable AI techniques

---

## 👩‍💻 Author

Nandini Goel
B.Tech Student | Aspiring Data Scientist
