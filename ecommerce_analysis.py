import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    silhouette_score
)

# Load CSV
FILE_PATH = "Online Retail.csv"

df = pd.read_csv(
    FILE_PATH,
    encoding="ISO-8859-1"
)

# Clean column names
df.columns = (
    df.columns
    .str.encode("ascii", "ignore")
    .str.decode("ascii")
    .str.strip()
)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ------------------------------------------------------------
# 2. DATA CLEANING
# ------------------------------------------------------------

# Convert date column
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Remove rows without CustomerID
df = df.dropna(subset=["CustomerID"])

# CustomerID should be integer/string-like
df["CustomerID"] = df["CustomerID"].astype(int)

# Remove cancelled invoices
# In Online Retail, cancelled invoice numbers generally start with C
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid quantities
df = df[df["Quantity"] > 0]

# Remove invalid prices
df = df[df["UnitPrice"] > 0]

# Remove duplicate rows
df = df.drop_duplicates()

# Calculate transaction revenue
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

print("\nCleaned shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())


# ------------------------------------------------------------
# 3. BASIC EDA
# ------------------------------------------------------------

print("\nBasic statistics:")
print(df[["Quantity", "UnitPrice", "TotalAmount"]].describe())


# Monthly revenue
monthly_revenue = (
    df.set_index("InvoiceDate")
      .resample("ME")["TotalAmount"]
      .sum()
)

plt.figure(figsize=(12, 5))
plt.plot(monthly_revenue.index, monthly_revenue.values)
plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Top 10 countries by revenue
country_revenue = (
    df.groupby("Country")["TotalAmount"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(10, 5))
sns.barplot(
    x=country_revenue.values,
    y=country_revenue.index
)
plt.title("Top 10 Countries by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Country")
plt.tight_layout()
plt.show()


# Revenue distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["TotalAmount"], bins=50, kde=True)
plt.title("Transaction Revenue Distribution")
plt.xlabel("Transaction Revenue")
plt.show()


# ------------------------------------------------------------
# 4. CREATE TIME WINDOWS
# ------------------------------------------------------------

# We use the historical period to create customer features
# and a future period to determine whether the customer churned.

max_date = df["InvoiceDate"].max()

print("\nMaximum transaction date:", max_date)

# Example:
# Historical period = everything before cutoff date
# Future period = 90 days after cutoff

cutoff_date = max_date - pd.Timedelta(days=90)

historical_df = df[df["InvoiceDate"] <= cutoff_date].copy()
future_df = df[df["InvoiceDate"] > cutoff_date].copy()

print("\nHistorical data:", historical_df.shape)
print("Future data:", future_df.shape)


# ------------------------------------------------------------
# 5. RFM ANALYSIS
# ------------------------------------------------------------

snapshot_date = historical_df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = historical_df.groupby("CustomerID").agg(
    Recency=("InvoiceDate",
             lambda x: (snapshot_date - x.max()).days),

    Frequency=("InvoiceNo", "nunique"),

    MonetaryValue=("TotalAmount", "sum")
)

print("\nRFM dataset:")
print(rfm.head())

print("\nRFM statistics:")
print(rfm.describe())


# ------------------------------------------------------------
# 6. DISTRIBUTION OF RFM VALUES
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.histplot(rfm["Recency"], kde=True, ax=axes[0])
axes[0].set_title("Recency Distribution")

sns.histplot(rfm["Frequency"], kde=True, ax=axes[1])
axes[1].set_title("Frequency Distribution")

sns.histplot(rfm["MonetaryValue"], kde=True, ax=axes[2])
axes[2].set_title("Monetary Value Distribution")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7. LOG TRANSFORMATION
# ------------------------------------------------------------

rfm_log = np.log1p(rfm)

# Standardize
scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(rfm_log)

rfm_scaled = pd.DataFrame(
    rfm_scaled,
    index=rfm.index,
    columns=rfm.columns
)


# ------------------------------------------------------------
# 8. FIND OPTIMAL NUMBER OF CLUSTERS
# ------------------------------------------------------------

inertia = []
silhouette_scores = []

K_RANGE = range(2, 9)

for k in K_RANGE:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    inertia.append(model.inertia_)

    silhouette_scores.append(
        silhouette_score(rfm_scaled, labels)
    )


# Elbow plot
plt.figure(figsize=(8, 5))
plt.plot(K_RANGE, inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.show()


# Silhouette score plot
plt.figure(figsize=(8, 5))
plt.plot(K_RANGE, silhouette_scores, marker="o")
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.show()


# ------------------------------------------------------------
# 9. K-MEANS CUSTOMER SEGMENTATION
# ------------------------------------------------------------

# Choose a reasonable number based on the plots.
N_CLUSTERS = 4

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nSilhouette Score:")
print(
    silhouette_score(
        rfm_scaled,
        rfm["Cluster"]
    )
)


# ------------------------------------------------------------
# 10. ANALYZE CUSTOMER SEGMENTS
# ------------------------------------------------------------

cluster_summary = (
    rfm.groupby("Cluster")
       .agg(
           Recency=("Recency", "mean"),
           Frequency=("Frequency", "mean"),
           MonetaryValue=("MonetaryValue", "mean"),
           Customers=("Cluster", "count")
       )
       .round(2)
)

print("\nCluster Summary:")
print(cluster_summary)


# ------------------------------------------------------------
# 11. ASSIGN BUSINESS-FRIENDLY SEGMENT NAMES
# ------------------------------------------------------------

# Rank clusters based on RFM characteristics.

cluster_summary["Score"] = (
    -cluster_summary["Recency"]
    + cluster_summary["Frequency"]
    + cluster_summary["MonetaryValue"] / 100
)

cluster_rank = (
    cluster_summary["Score"]
    .rank(ascending=False)
    .astype(int)
)

segment_names = {}

for cluster, rank in cluster_rank.items():

    if rank == 1:
        segment_names[cluster] = "High Value Customers"

    elif rank == 2:
        segment_names[cluster] = "Loyal Customers"

    elif rank == 3:
        segment_names[cluster] = "Potential Customers"

    else:
        segment_names[cluster] = "At Risk Customers"


rfm["Segment"] = rfm["Cluster"].map(segment_names)

print("\nCustomer segment counts:")
print(rfm["Segment"].value_counts())


# ------------------------------------------------------------
# 12. VISUALIZE CUSTOMER SEGMENTS
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="MonetaryValue",
    hue="Segment",
    size="Frequency",
    sizes=(30, 300)
)

plt.title("Customer Segmentation: Recency vs Monetary Value")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 13. CREATE CHURN TARGET USING FUTURE BEHAVIOR
# ------------------------------------------------------------

# Customers who made ANY purchase in the future period
# are considered retained.
#
# Customers who made NO purchase in the future period
# are considered churned.

future_customers = set(
    future_df["CustomerID"].unique()
)

rfm["Churn"] = (
    ~rfm.index.isin(future_customers)
).astype(int)

print("\nChurn distribution:")
print(rfm["Churn"].value_counts())

print("\nChurn percentage:")
print(rfm["Churn"].mean() * 100)


# ------------------------------------------------------------
# 14. CREATE ML FEATURES
# ------------------------------------------------------------

# IMPORTANT:
# Do NOT use Recency directly to define/predict churn.
#
# We also do NOT use Cluster as a feature because Cluster itself
# was created partly from Recency.
#
# We only use historical customer behavior.

X = rfm[
    [
        "Frequency",
        "MonetaryValue"
    ]
].copy()

# Additional useful historical features
historical_customer_features = historical_df.groupby(
    "CustomerID"
).agg(

    TotalQuantity=("Quantity", "sum"),

    UniqueProducts=("StockCode", "nunique"),

    UniqueInvoices=("InvoiceNo", "nunique"),

    AverageOrderValue=("TotalAmount", "mean"),

    LifetimeDays=(
        "InvoiceDate",
        lambda x: (x.max() - x.min()).days
    )
)

# Combine features
X = X.join(historical_customer_features)

y = rfm["Churn"]


print("\nML Features:")
print(X.head())

print("\nFeature shape:", X.shape)


# ------------------------------------------------------------
# 15. HANDLE SKEWED NUMERIC FEATURES
# ------------------------------------------------------------

X = np.log1p(X)


# ------------------------------------------------------------
# 16. TRAIN / TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------------------------
# 17. LOGISTIC REGRESSION
# ------------------------------------------------------------

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(
    X_train,
    y_train
)

logistic_predictions = logistic_model.predict(X_test)

logistic_probabilities = (
    logistic_model.predict_proba(X_test)[:, 1]
)


print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

print(
    classification_report(
        y_test,
        logistic_predictions
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(
        y_test,
        logistic_probabilities
    )
)


# ------------------------------------------------------------
# 18. RANDOM FOREST
# ------------------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(
    X_train,
    y_train
)

rf_predictions = rf_model.predict(X_test)

rf_probabilities = (
    rf_model.predict_proba(X_test)[:, 1]
)


print("\n==============================")
print("RANDOM FOREST")
print("==============================")

print(
    classification_report(
        y_test,
        rf_predictions
    )
)

print(
    "ROC-AUC:",
    roc_auc_score(
        y_test,
        rf_probabilities
    )
)


# ------------------------------------------------------------
# 19. MODEL COMPARISON
# ------------------------------------------------------------

model_comparison = pd.DataFrame({

    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],

    "Accuracy": [
        accuracy_score(
            y_test,
            logistic_predictions
        ),
        accuracy_score(
            y_test,
            rf_predictions
        )
    ],

    "Precision": [
        precision_score(
            y_test,
            logistic_predictions,
            zero_division=0
        ),
        precision_score(
            y_test,
            rf_predictions,
            zero_division=0
        )
    ],

    "Recall": [
        recall_score(
            y_test,
            logistic_predictions,
            zero_division=0
        ),
        recall_score(
            y_test,
            rf_predictions,
            zero_division=0
        )
    ],

    "F1": [
        f1_score(
            y_test,
            logistic_predictions,
            zero_division=0
        ),
        f1_score(
            y_test,
            rf_predictions,
            zero_division=0
        )
    ],

    "ROC-AUC": [
        roc_auc_score(
            y_test,
            logistic_probabilities
        ),
        roc_auc_score(
            y_test,
            rf_probabilities
        )
    ]

})

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(
    model_comparison.round(3)
)


# ------------------------------------------------------------
# 20. CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_test,
    rf_predictions
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest - Churn Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# ------------------------------------------------------------
# 21. FEATURE IMPORTANCE
# ------------------------------------------------------------

feature_importance = pd.DataFrame({

    "Feature": X.columns,

    "Importance": rf_model.feature_importances_

})

feature_importance = (
    feature_importance
    .sort_values(
        "Importance",
        ascending=False
    )
)

print("\nFeature Importance:")
print(feature_importance)


plt.figure(figsize=(9, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()

plt.show()


# ------------------------------------------------------------
# 22. CUSTOMER CHURN PROBABILITIES
# ------------------------------------------------------------

results = X_test.copy()

results["ActualChurn"] = y_test

results["PredictedChurn"] = rf_predictions

results["ChurnProbability"] = np.round(
    rf_probabilities,
    3
)

# Add customer IDs
results.index.name = "CustomerID"

# Sort highest risk first
high_risk_customers = (
    results
    .sort_values(
        "ChurnProbability",
        ascending=False
    )
)

print("\n==============================")
print("HIGH-RISK CUSTOMERS")
print("==============================")

print(
    high_risk_customers.head(20)
)


# ------------------------------------------------------------
# 23. ADD CUSTOMER SEGMENT TO RESULTS
# ------------------------------------------------------------

high_risk_customers = high_risk_customers.join(
    rfm[["Segment"]]
)

print("\nHigh-risk customers with segments:")

print(
    high_risk_customers[
        [
            "Segment",
            "ActualChurn",
            "PredictedChurn",
            "ChurnProbability"
        ]
    ].head(20)
)


# ------------------------------------------------------------
# 24. SAVE RESULTS
# ------------------------------------------------------------

high_risk_customers.to_csv(
    "high_risk_customers.csv"
)

rfm.to_csv(
    "customer_segments.csv"
)

model_comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nFiles saved:")
print("high_risk_customers.csv")
print("customer_segments.csv")
print("model_comparison.csv")


# ------------------------------------------------------------
# 25. FINAL SUMMARY
# ------------------------------------------------------------

print("\n====================================")
print("PROJECT SUMMARY")
print("====================================")

print("Number of customers:", len(rfm))

print(
    "Churn rate:",
    round(rfm["Churn"].mean() * 100, 2),
    "%"
)

print(
    "Number of segments:",
    N_CLUSTERS
)

print(
    "Best model based on ROC-AUC:"
)

best_model = model_comparison.loc[
    model_comparison["ROC-AUC"].idxmax(),
    "Model"
]

print(best_model)

print("\nProject completed successfully.")