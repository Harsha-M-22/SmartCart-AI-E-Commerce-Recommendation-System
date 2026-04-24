import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import AgglomerativeClustering

st.set_page_config(page_title="SmartCart - Customer Segmentation", page_icon="🛒", layout="wide")

st.title("🛒 SmartCart: Customer Segmentation Dashboard")
st.markdown("Upload your customer data to discover meaningful customer segments using ML clustering.")

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Settings")
n_clusters = st.sidebar.slider("Number of Clusters", 2, 8, 4)
uploaded_file = st.sidebar.file_uploader("Upload CSV (smartcart_customers.csv)", type=["csv"])

CLUSTER_LABELS = {
    0: "💰 High-Value Loyalists",
    1: "👨‍👩‍👧 Budget Families",
    2: "🌟 Mid-Tier Regulars",
    3: "🆕 New / Low Spenders",
}

PAL = ["#e63946", "#457b9d", "#f4a261", "#2a9d8f"]


# ── Helper: full pipeline ─────────────────────────────────────────────────────
def run_pipeline(df, n_clusters):
    df = df.copy()

    # Preprocessing
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Age"] = 2026 - df["Year_Birth"]
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    ref = df["Dt_Customer"].max()
    df["Customer_Tenure_Days"] = (ref - df["Dt_Customer"]).dt.days
    df["Total_Spending"] = (df["MntWines"] + df["MntFruits"] + df["MntMeatProducts"]
                            + df["MntFishProducts"] + df["MntSweetProducts"] + df["MntGoldProds"])
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace({
        "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
        "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate"
    })
    df["Living_With"] = df["Marital_Status"].replace({
        "Married": "Partner", "Together": "Partner",
        "Single": "Alone", "Divorced": "Alone",
        "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"
    })

    drop_cols = (["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer"]
                 + ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
                    "MntSweetProducts", "MntGoldProds"])
    df_cleaned = df.drop(columns=drop_cols)

    # Outlier removal
    df_cleaned = df_cleaned[(df_cleaned["Age"] < 90) & (df_cleaned["Income"] < 600_000)]

    # Encoding
    cat_cols = ["Education", "Living_With"]
    ohe = OneHotEncoder(sparse_output=False)
    enc = ohe.fit_transform(df_cleaned[cat_cols])
    enc_df = pd.DataFrame(enc, columns=ohe.get_feature_names_out(cat_cols), index=df_cleaned.index)
    df_encoded = pd.concat([df_cleaned.drop(columns=cat_cols), enc_df], axis=1)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_encoded)

    # PCA
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    # Clustering
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(X_pca)

    df_encoded["Cluster"] = labels
    df_encoded["PCA1"] = X_pca[:, 0]
    df_encoded["PCA2"] = X_pca[:, 1]
    df_encoded["PCA3"] = X_pca[:, 2]

    return df_encoded, X_pca, labels, pca


# ── Main ──────────────────────────────────────────────────────────────────────
if uploaded_file:
    df_raw = pd.read_csv("smartcart_customers.csv")
    st.success(f"✅ Loaded {len(df_raw)} records with {df_raw.shape[1]} columns.")

    with st.spinner("Running ML pipeline..."):
        df_result, X_pca, labels, pca = run_pipeline(df_raw, n_clusters)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🔵 3D Clusters", "🧠 Cluster Profiles", "📋 Data"])

    with tab1:
        st.subheader("Cluster Distribution")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots()
            counts = pd.Series(labels).value_counts().sort_index()
            ax.bar([f"Cluster {i}" for i in counts.index], counts.values,
                   color=PAL[:n_clusters])
            ax.set_ylabel("Count")
            ax.set_title("Customers per Cluster")
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots()
            ax.pie(counts.values, labels=[f"C{i}" for i in counts.index],
                   colors=PAL[:n_clusters], autopct="%1.1f%%", startangle=140)
            ax.set_title("Cluster Share")
            st.pyplot(fig)
            plt.close()

        st.subheader("Income vs Total Spending by Cluster")
        fig, ax = plt.subplots(figsize=(9, 5))
        for i in sorted(df_result["Cluster"].unique()):
            sub = df_result[df_result["Cluster"] == i]
            ax.scatter(sub["Total_Spending"], sub["Income"], label=f"Cluster {i}",
                       alpha=0.6, color=PAL[i % len(PAL)])
        ax.set_xlabel("Total Spending")
        ax.set_ylabel("Income")
        ax.legend()
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.subheader("3D PCA Cluster Visualisation")
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(111, projection="3d")
        for i in sorted(set(labels)):
            mask = labels == i
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                       label=f"Cluster {i}", alpha=0.6, color=PAL[i % len(PAL)])
        ax.set_xlabel("PCA1")
        ax.set_ylabel("PCA2")
        ax.set_zlabel("PCA3")
        ax.set_title("3D Customer Clusters")
        ax.legend()
        st.pyplot(fig)
        plt.close()

        var = pca.explained_variance_ratio_
        st.info(f"PCA explains **{var.sum()*100:.1f}%** of variance  "
                f"(PC1={var[0]*100:.1f}%, PC2={var[1]*100:.1f}%, PC3={var[2]*100:.1f}%)")

    with tab3:
        st.subheader("Cluster Summary (Mean Values)")
        summary_cols = ["Income", "Total_Spending", "Age", "Total_Children",
                        "Customer_Tenure_Days", "Recency", "NumWebPurchases",
                        "NumStorePurchases", "Cluster"]
        summary_cols = [c for c in summary_cols if c in df_result.columns]
        summary = df_result[summary_cols].groupby("Cluster").mean().round(1)
        st.dataframe(summary.style.background_gradient(cmap="YlOrRd", axis=0), use_container_width=True)

        st.subheader("Key Metrics per Cluster")
        cols = st.columns(n_clusters)
        for i, col in enumerate(cols):
            sub = df_result[df_result["Cluster"] == i]
            with col:
                label = CLUSTER_LABELS.get(i, f"Cluster {i}")
                st.metric(label, f"n={len(sub)}")
                st.write(f"💵 Avg Income: **₹{sub['Income'].mean():,.0f}**")
                st.write(f"🛍️ Avg Spend: **₹{sub['Total_Spending'].mean():,.0f}**")
                st.write(f"📅 Avg Age: **{sub['Age'].mean():.0f}**")

    with tab4:
        st.subheader("Processed Data with Cluster Labels")
        st.dataframe(df_result.head(100), use_container_width=True)
        csv = df_result.to_csv(index=False).encode()
        st.download_button("⬇️ Download Segmented Data", csv,
                           file_name="smartcart_segmented.csv", mime="text/csv")

else:
    st.info("👈 Upload your `smartcart_customers.csv` file from the sidebar to get started.")
    st.markdown("""
    ### 📌 What this app does
    1. **Cleans** your customer data automatically
    2. **Engineers features** — Age, Spending, Tenure, Family size
    3. **Encodes & Scales** categorical and numerical features
    4. **Reduces dimensions** using PCA (3 components)
    5. **Segments customers** using Agglomerative Clustering
    6. **Visualises** clusters in 3D and shows business insights
    
    ### 📁 Expected CSV Columns
    `ID, Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome,  
    Dt_Customer, Recency, MntWines, MntFruits, MntMeatProducts,  
    MntFishProducts, MntSweetProducts, MntGoldProds, NumWebPurchases, NumStorePurchases, Response`
    """)
