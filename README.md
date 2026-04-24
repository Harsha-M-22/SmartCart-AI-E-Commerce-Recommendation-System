# 🛒 SmartCart — Customer Segmentation

A machine learning project that segments customers of a retail/e-commerce store into meaningful groups using **unsupervised learning** (K-Means & Agglomerative Clustering).

## 🚀 Live Demo
> Deploy link will appear here after you push and deploy.

## 📌 Project Overview

SmartCart analyzes customer behavior and demographics to uncover hidden segments — helping businesses personalize marketing, improve retention, and increase revenue.

### Techniques Used
- **Exploratory Data Analysis** — distributions, outliers, correlations
- **Feature Engineering** — Age, Total Spending, Customer Tenure, Family size
- **Dimensionality Reduction** — PCA (3 components)
- **Clustering** — KMeans + Agglomerative Clustering
- **Cluster Evaluation** — Elbow Method + Silhouette Score

## 🗂️ Project Structure

```
smartcart/
├── app.py                      # Streamlit web app
├── smartcart__1_.ipynb         # Full EDA + ML notebook
├── smartcart_customers.csv     # Dataset (add your own)
├── requirements.txt
└── README.md
```

## 🧠 Cluster Insights (4 Segments)

| Cluster | Label | Characteristics |
|---------|-------|-----------------|
| 0 | 💰 High-Value Loyalists | High income, high spending, older |
| 1 | 👨‍👩‍👧 Budget Families | Mid income, children at home, moderate spend |
| 2 | 🌟 Mid-Tier Regulars | Average across all metrics |
| 3 | 🆕 New / Low Spenders | Lower income, newer customers |

## 🛠️ Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/smartcart.git
cd smartcart
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub → Select repo → Set `app.py` as main file
4. Click **Deploy** ✅

## 📦 Tech Stack

`Python` · `Pandas` · `Scikit-learn` · `Matplotlib` · `Seaborn` · `Streamlit`

---
Made with ❤️ for SmartCart customer analytics
