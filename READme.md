# 🧠 Customer Segmentation using K-Means Clustering

This project segments mall customers into meaningful groups using **unsupervised machine learning** (K-Means clustering). It helps businesses understand customer behavior and target different marketing strategies accordingly.

---

## 📌 Features

- Clusters customers based on:
  - Gender
  - Age
  - Annual Income (₹)
  - Spending Score (1–100)
- Uses **K-Means Clustering** and **Principal Component Analysis (PCA)** for visualization
- Includes an interactive **Streamlit web app**
- Accepts **Annual Income in INR**, converts internally to match trained model
- Predicts customer segment with label and explanation

---


## 📊 Tech Stack

- Python
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- PCA
- Streamlit
- Joblib

---

## 🧠 Clusters Identified

| Cluster | Description                    |
|---------|--------------------------------|
| 0       | 🧓 Senior Balanced Spenders     |
| 1       | 💼 Cautious High Earners        |
| 2       | 💳 Young Premium Buyers         |
| 3       | 💸 Affluent Active Buyers       |
| 4       | 🧒 Budget Trendsetters          |

---

## 📈 Visualizations

- Income vs Spending Score scatter plot
- PCA 2D projection of customer clusters

---

## 📝 Dataset

- Source: [Kaggle - Mall Customer Segmentation Data]
