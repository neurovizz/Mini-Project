
import os
import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

os.makedirs("trained_models", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# 1. Load dataset
data = pd.read_csv(
    "datasets/mall customers/Mall_Customers.csv"
)

# 2. Select customer features
features = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

X = data[features].copy()

# 3. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Test different cluster counts
results = []

best_score = -1
best_model = None
best_k = None

for k in range(2, 11):

    print("\nTesting clusters:", k)

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    inertia = model.inertia_

    print("Silhouette Score:", round(score, 4))
    print("Inertia:", round(inertia, 2))

    results.append({
        "Clusters": k,
        "Silhouette Score": round(score, 4),
        "Inertia": round(inertia, 2)
    })

    if score > best_score:
        best_score = score
        best_model = model
        best_k = k

# 5. Save best model and scaler
joblib.dump(
    best_model,
    "trained_models/mall_customers_kmeans_tuned.pkl"
)

joblib.dump(
    scaler,
    "trained_models/mall_customers_scaler_tuned.pkl"
)

# 6. Save customer cluster assignments
data["Customer_Cluster"] = best_model.labels_

data.to_csv(
    "visualizations/mall_customer_clusters_tuned.csv",
    index=False
)

# 7. Save tuning results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "visualizations/mall_tuning_results.csv",
    index=False
)

# 8. Display final results
print("\n" + "=" * 50)
print("MALL CUSTOMER TUNING COMPLETED!")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nBest number of clusters:", best_k)
print("Best silhouette score:", round(best_score, 4))

print("\nTuned model and scaler saved!")
print("Results saved in visualizations/")
