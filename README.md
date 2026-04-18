# 🍽️ Zomato Restaurant Rating Prediction

A **Streamlit** web application that performs Exploratory Data Analysis and predicts restaurant ratings for Bangalore-based Zomato restaurants using Machine Learning.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange?logo=scikit-learn)

---

## 📋 Table of Contents

- [About](#about)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Models & Results](#models--results)
- [Project Structure](#project-structure)
- [Conclusions](#conclusions)

---

## About

This project analyzes **51,000+ restaurants** listed on Zomato in Bangalore, India. It cleans and explores the data through interactive visualizations, then trains multiple regression models to predict a restaurant's rating based on features like online ordering, table booking, votes, location, cuisine, cost, and more.

---

## Features

| Page | Description |
|------|-------------|
| **📊 Overview** | Key metrics dashboard, dataset preview, and project description |
| **🔍 EDA** | Interactive Plotly charts — top chains, online order/table booking distribution, rating/cost/votes histograms, scatter plots, and correlation heatmap |
| **🤖 Model Training** | Trains 4 ML models, displays R²/MAE/RMSE comparison cards, bar chart, and actual-vs-predicted scatter |
| **🎯 Predict Rating** | Input restaurant features via dropdowns and get a predicted rating |

---

## Tech Stack

- **Frontend:** Streamlit
- **Visualization:** Plotly, Seaborn, Matplotlib
- **ML:** scikit-learn (Linear Regression, Decision Tree, Random Forest, Extra Trees)
- **Data:** Pandas, NumPy

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/zomato-rating-prediction.git
cd zomato-rating-prediction
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## Dataset

- **Source:** [Kaggle – Zomato Bangalore Restaurants](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants)
- **File:** `zomato.csv`
- **Raw size:** 51,717 rows × 17 columns
- **After cleaning:** ~23,000 rows × 15 columns

### Key columns used for prediction:
| Feature | Description |
|---------|-------------|
| `online_order` | Online ordering available (Yes/No) |
| `book_table` | Table booking available (Yes/No) |
| `votes` | Total votes received |
| `location` | Restaurant neighbourhood |
| `rest_type` | Type of restaurant |
| `cuisines` | Cuisines offered |
| `cost` | Approximate cost for two people (₹) |
| `menu_item` | Menu items available |

**Target:** `rate` (restaurant rating out of 5)

---

## Models & Results

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| Linear Regression | ~0.228 | — | — |
| Decision Tree | ~0.374 | — | — |
| Random Forest | ~0.881 | — | — |
| **Extra Trees** 🏆 | **~0.933** | — | — |

> **Best Model:** Extra Trees Regressor with R² ≈ 0.933

---

## Project Structure

```
zomato-rating-prediction/
├── app.py                          # Streamlit application
├── zomato.csv                      # Raw dataset
├── zomato-rating-prediction.ipynb  # Original Jupyter notebook
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

---

## Conclusions

- **Onesta**, **Empire Restaurant** & **KFC** are the most famous restaurant chains in Bangalore.
- Most restaurants offer **online ordering**, but most do **NOT** offer **table booking**.
- Most ratings fall between **3.5 and 4.5**.
- **Koramangala 5th Block**, **BTM** & **Indiranagar** have the highest restaurant density.
- **Casual Dining** and **Quick Bites** are the most common restaurant types.
- **North Indian** cuisine is the most popular.
- **Votes** is the most correlated feature with rating.
- **Extra Trees Regressor** outperforms all other models with an R² of ~0.933.

---

## 📄 License

This project is for educational purposes.
