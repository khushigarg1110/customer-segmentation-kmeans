# Section 1: Imports & Setup
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Customer Segment App")

# Load model and scaler
scaler = joblib.load('scaler.pkl')
kmeans = joblib.load('kmeans_model.pkl')

# Cluster label + recommendation mappings
recommendations = {
    0: {
        "label": "🧓 Senior Balanced Spenders",
        "suggestion": "Offer health-related or comfortable lifestyle products with moderate pricing and loyalty points."
    },
    1: {
        "label": "💼 Cautious High Earners",
        "suggestion": "Introduce exclusive premium services or memberships. Emphasize long-term value."
    },
    2: {
        "label": "💳 Young Premium Buyers",
        "suggestion": "Promote trending luxury items, limited-time deals, or fashion/tech gadgets."
    },
    3: {
        "label": "💸 Affluent Active Buyers",
        "suggestion": "Bundle high-end products, premium subscriptions, or VIP offers."
    },
    4: {
        "label": "🧒 Budget Trendsetters",
        "suggestion": "Offer discounts, trendy budget-friendly items, and referral bonuses."
    }
}

cluster_names = {
    0: "🧓 Senior Balanced Spenders",
    1: "💼 Cautious High Earners",
    2: "💳 Young Premium Buyers",
    3: "💸 Affluent Active Buyers",
    4: "🧒 Budget Trendsetters"
}

# Load dataset with cluster info for dashboard
df = pd.read_csv("clustered_customers.csv")

# App tabs
tab = st.sidebar.radio("Choose a section:", ["🔍 Predict Segment", "📊 Cluster Summary"])

# --------------------------------------------
# Predict Segment Tab
if tab == "🔍 Predict Segment":
    st.title("🧠 Customer Segment Predictor")
    st.write("Enter customer details to find out which segment they belong to.")

    # User inputs
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 18, 70, 30)
    income_inr = st.number_input("Annual Income (in ₹)", min_value=100000, max_value=20000000, step=50000)
    score = st.slider("Spending Score (1-100)", 1, 100, 50)

    # Convert inputs
    gender_num = 1 if gender == "Male" else 0
    income_kdollar = income_inr / (1000 * 83)  # Convert INR to k$

    if st.button("Predict Segment"):
        input_data = np.array([[gender_num, age, income_kdollar, score]])
        scaled_input = scaler.transform(input_data)
        cluster = kmeans.predict(scaled_input)[0]

        if cluster in recommendations:
            segment = recommendations[cluster]["label"]
            advice = recommendations[cluster]["suggestion"]

            st.success(f"Predicted Segment: {segment} (Cluster {cluster})")
            st.info(f"🛍️ Recommendation: {advice}")
        else:
            st.warning(f"Cluster {cluster} is not recognized. Please check your model.")

# --------------------------------------------
# Cluster Summary Tab
elif tab == "📊 Cluster Summary":
    st.title("📊 Cluster Summary Dashboard")

    cluster_summary = df.groupby("Cluster").agg({
        'Age': 'mean',
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean',
        'Gender': lambda x: (x == 1).mean()  # % Male
    }).round(2)

    cluster_summary.rename(columns={"Gender": "% Male"}, inplace=True)

    st.subheader("📋 Average Values by Cluster")
    st.dataframe(cluster_summary)

    st.subheader("👥 Customers per Cluster")
    cluster_counts = df['Cluster'].value_counts().sort_index()
    st.bar_chart(cluster_counts)

    st.subheader("📈 Average Spending Score per Cluster")
    st.bar_chart(cluster_summary["Spending Score (1-100)"])
