# Sentiment Analysis Project

A machine learning pipeline to classify text sentiment using natural language processing (NLP) and supervised learning.

## 🚀 Project Overview
This project performs sentiment analysis on a custom dataset. The workflow includes data gathering from multiple sources, rigorous text preprocessing, and classification using a linear model.

## 🛠️ The Pipeline
1.  **Data Gathering**: 
    * Combined **synthetic data** with real-world datasets from **Kaggle**.
2.  **Preprocessing**: 
    * Cleaned and prepared raw text for analysis (lowercasing, removing noise, etc.).
3.  **Feature Extraction**: 
    * Converted text into numerical format using **TF-IDF Vectorization** (Term Frequency-Inverse Document Frequency).
4.  **Model Training**: 
    * Trained a **Linear Classifier** (Logistic Regression) using **Scikit-Learn**.
5.  **Prediction**: 
    * Used the trained model to predict sentiment on new, unseen data strings.

## 📁 Project Structure
* `stage_a_baseline.py`: The main script for training and evaluation.
* `data.csv`: The combined dataset used for the project.
* `Reports/`: Contains performance metrics and analysis results.
* `.venv/`: (Local only) Virtual environment for dependencies.

## ⚙️ Installation & Usage
1. Activate your virtual environment:
   ```bash
   source .venv/Scripts/activate