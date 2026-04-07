# Suspicious Job Detection System Using Machine Learning

## Overview
This project is developed to identify whether a job posting is genuine or suspicious. It uses Machine Learning along with simple rule-based checks to detect patterns commonly found in fraudulent job descriptions such as payment requests, certification requirements, and unrealistic offers.

---

## Project Structure
The project is organized as follows:

- data/ → contains the dataset (fake_job_postings.csv)  
- main.py → used for training the machine learning model  
- app.py → Streamlit application for user interaction  
- model.pkl → saved trained model  
- vectorizer.pkl → saved TF-IDF vectorizer  
- requirements.txt → list of required libraries  

---

## Libraries Used
The following libraries were used in this project:

- pandas  
- numpy  
- scikit-learn  
- nltk  
- streamlit  

---

## Approach
The system follows these steps:

1. Data Cleaning  
   The job descriptions are cleaned by removing unnecessary characters and stopwords.

2. Feature Extraction  
   TF-IDF vectorization with n-grams is used to convert text into numerical form.

3. Model Training  
   A Logistic Regression model is trained on the dataset.

4. Rule-Based Filtering  
   Additional rules are applied to detect suspicious patterns such as:
   - certification requirements  
   - payment or registration fees  
   - no interview process  

5. Prediction  
   The final result is shown as either:
   - Genuine Job  
   - Suspicious Job  

---

## Model Performance
The model achieved an accuracy of approximately 83% on the test dataset.

Performance highlights:
- Precision: around 0.86 for detecting suspicious jobs  
- Recall: around 0.82, helping identify most fraudulent cases  
- F1-score: balanced performance between precision and recall  

The system is designed to prioritize detection of suspicious job postings rather than only maximizing accuracy.

---

## Final Outcome
The system successfully detects suspicious job postings based on both learned patterns and predefined rules.  

- Genuine job descriptions are classified based on structured and professional content  
- Suspicious jobs are flagged when patterns such as payment requests, certifications, or unrealistic claims are detected  

This project shows how Machine Learning can be combined with rule-based logic to solve real-world problems more effectively.

---

## Author
Chowki Sai Tejaswini