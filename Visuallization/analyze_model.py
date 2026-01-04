import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model = joblib.load("../Artifacts/final_model_lr.pkl")
scaler = joblib.load("../Artifacts/scaler_lr.pkl")
location_score = joblib.load("../Artifacts/location_score.pkl")

df = pd.read_csv("../Data/HouseNew.csv")

df['Elevator'] = df['Elevator'].astype(int)
df['Parking'] = df['Parking'].astype(int)
df['Warehouse'] = df['Warehouse'].astype(int)
df['Floor'] = df['Floor'].fillna(df['Floor'].median())

df = df[df['Room'] > 0]
df['AreaPerRoom'] = df['Area'] / df['Room']
df['Age'] = 1404 - df['YearOfConstruction']

df['LogPrice'] = np.log(df['Price'])

df['LocationScore'] = df['Address'].map(location_score)
df['LocationScore'] = df['LocationScore'].fillna(np.mean(list(location_score.values())))

features = [
    'LocationScore', 'Floor', 'Room', 'AreaPerRoom',
    'Age', 'Elevator', 'Parking', 'Warehouse'
]

X = df[features]
X_scaled = scaler.transform(X)

y_true = df['LogPrice']
y_pred = model.predict(X_scaled)


plt.figure(figsize=(8,6))
plt.scatter(
    y_true,
    y_pred,
    c=y_true,
    cmap="viridis",
    alpha=0.6
)

min_val = min(y_true.min(), y_pred.min())
max_val = max(y_true.max(), y_pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="red",
    linestyle="--",
    linewidth=2
)

plt.xlabel("Actual Log Price")
plt.ylabel("Predicted Log Price")
plt.title("Actual vs Predicted (Log Scale)")
plt.colorbar(label="Log Price")
plt.tight_layout()
plt.show()


residuals = y_true - y_pred

plt.figure(figsize=(8,6))
plt.scatter(
    y_true,
    residuals,
    c=np.abs(residuals),
    cmap="plasma",
    alpha=0.6
)

plt.axhline(0, color="black", linestyle="--", linewidth=2)
plt.xlabel("Actual Log Price")
plt.ylabel("Residual")
plt.title("Residuals vs Actual Price")
plt.colorbar(label="Absolute Residual")
plt.tight_layout()
plt.show()

coef_df = pd.DataFrame({
    "Feature": features,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

plt.figure(figsize=(9,5))
plt.barh(
    coef_df["Feature"],
    coef_df["Coefficient"],
    color = "teal",
    edgecolor="black",
    label="Coefficient"
)

plt.xlabel("Coefficient Value")
plt.title("Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


sns.boxplot(x=df['LogPrice'])
plt.title("Boxplot of Log Price")
plt.show()

sns.boxplot(x=df['Price'])
plt.title("Boxplot of Price")
plt.show()


plt.figure(figsize=(10,6))
sns.heatmap(df[features + ['LogPrice']].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,5))
for i, feat in enumerate(['Room', 'AreaPerRoom', 'Age', 'Floor'], 1):
    plt.subplot(1,4,i)
    sns.histplot(df[feat], bins=20, kde=True, color="skyblue")
    plt.title(f"{feat} Distribution")
plt.tight_layout()
plt.show()
