import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import TimeSeriesSplit, learning_curve

# Create output directory for saved plots
os.makedirs("diagnostic_plots", exist_ok=True)

# 1. Load & sort chronologically
df = pd.read_csv("solar_cross_site_data_final.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d-%m-%Y %H:%M")
df = df.sort_values(["site_name", "timestamp"]).reset_index(drop=True)

# 2. Plot 1: Data Balance (Zone counts, Site counts, Target distribution)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

df["zone"].value_counts().plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set_title("Rows by Climate Zone")
axes[0].set_ylabel("Row Count")
axes[0].tick_params(axis="x", rotation=15)

df["site_name"].value_counts().plot(kind="bar", ax=axes[1], color="teal")
axes[1].set_title("Rows by Site")
axes[1].set_ylabel("Row Count")
axes[1].tick_params(axis="x", rotation=25)

axes[2].hist(df["ALLSKY_SFC_SW_DWN"], bins=40, color="darkorange", edgecolor="black", alpha=0.8)
axes[2].set_title("Target (GHI) Distribution")
axes[2].set_xlabel("ALLSKY_SFC_SW_DWN (W/m²)")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("diagnostic_plots/01_data_balance.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. Plot 2: Missing Values & Daytime vs Nighttime Balance per Site
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

missing_counts = df.isnull().sum()
missing_counts.plot(kind="bar", ax=axes[0], color="crimson")
axes[0].set_title("Missing Values per Column")
axes[0].set_ylabel("Null Count")
axes[0].tick_params(axis="x", rotation=45)

df["is_daytime"] = np.where(df["ALLSKY_SFC_SW_DWN"] > 0, "Daytime (GHI > 0)", "Nighttime (GHI = 0)")
day_night = pd.crosstab(df["site_name"], df["is_daytime"])
day_night.plot(kind="bar", stacked=True, ax=axes[1], color=["goldenrod", "midnightblue"])
axes[1].set_title("Daytime vs. Nighttime Rows per Site")
axes[1].set_ylabel("Row Count")
axes[1].tick_params(axis="x", rotation=25)
axes[1].legend(title="")

plt.tight_layout()
plt.savefig("diagnostic_plots/02_missing_and_day_night_balance.png", dpi=300, bbox_inches="tight")
plt.close()

# 4. Plot 3: Overfitting vs. Underfitting Check (Learning Curve on a single site)
feature_cols = [
    "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DHI", "CLRSKY_SFC_SW_DWN",
    "T2M", "RH2M", "WS10M", "CLOUD_AMT", "latitude", "longitude"
]
target_col = "ALLSKY_SFC_SW_DWN"

site_df = df[df["site_name"] == "RJ_Jodhpur"].dropna(subset=feature_cols + [target_col]).copy()
X = site_df[feature_cols]
y = site_df[target_col]

rmse_scorer = make_scorer(lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)), greater_is_better=False)
tscv = TimeSeriesSplit(n_splits=5)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
train_sizes, train_scores, val_scores = learning_curve(
    estimator=model,
    X=X,
    y=y,
    cv=tscv,
    scoring=rmse_scorer,
    train_sizes=np.linspace(0.1, 1.0, 6),
    n_jobs=-1
)

train_rmse = -train_scores.mean(axis=1)
val_rmse = -val_scores.mean(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_rmse, "o-", label="Training RMSE")
plt.plot(train_sizes, val_rmse, "s-", label="Validation RMSE (TimeSeriesSplit)")
plt.title("Overfitting vs. Underfitting Check (Learning Curve - RJ_Jodhpur)")
plt.xlabel("Training Samples")
plt.ylabel("RMSE (W/m²)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("diagnostic_plots/03_learning_curve_fit_check.png", dpi=300, bbox_inches="tight")
plt.close()

# 5. Plot 4: Model Complexity Curve (Tree Depth vs. Train/Val RMSE)
depths = [2, 4, 6, 8, 10, 14, 18, None]
depth_labels = [str(d) if d is not None else "None" for d in depths]
split_idx = int(len(site_df) * 0.5)  # Chronological 50/50 split (Jan-Jun vs Jul-Dec)

X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
X_val, y_val = X.iloc[split_idx:], y.iloc[split_idx:]

train_depth_rmse = []
val_depth_rmse = []

for d in depths:
    rf = RandomForestRegressor(n_estimators=100, max_depth=d, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    train_depth_rmse.append(np.sqrt(mean_squared_error(y_train, rf.predict(X_train))))
    val_depth_rmse.append(np.sqrt(mean_squared_error(y_val, rf.predict(X_val))))

plt.figure(figsize=(8, 5))
plt.plot(depth_labels, train_depth_rmse, "o-", label="Train RMSE (Jan–Jun)")
plt.plot(depth_labels, val_depth_rmse, "s-", label="Validation RMSE (Jul–Dec)")
plt.title("Model Complexity Check: Tree Depth vs. RMSE (RJ_Jodhpur)")
plt.xlabel("Max Tree Depth")
plt.ylabel("RMSE (W/m²)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("diagnostic_plots/04_complexity_curve_tree_depth.png", dpi=300, bbox_inches="tight")
plt.close()

print("All 4 diagnostic plots saved in the 'diagnostic_plots/' folder.")