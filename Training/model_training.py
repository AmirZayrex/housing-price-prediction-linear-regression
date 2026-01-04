import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

df = pd.read_csv('../Data/HouseNew.csv')

df['Elevator'] = df['Elevator'].astype(int)
df['Parking'] = df['Parking'].astype(int)
df['Warehouse'] = df['Warehouse'].astype(int)
df['Floor'] = df['Floor'].fillna(df['Floor'].median()).round().astype(int)
df['Address'] = df['Address'].fillna('Unknown')
df = df[df['Room'] > 0]

df['AreaPerRoom'] = df['Area'] / df['Room']
current_year = 1404
df['Age'] = current_year - df['YearOfConstruction']

Q1 = df['Price'].quantile(0.25)
Q3 = df['Price'].quantile(0.75)
IQR = Q3 - Q1
lower_price = Q1 - 1.5 * IQR
upper_price = Q3 + 1.5 * IQR
df = df[(df['Price'] >= lower_price) & (df['Price'] <= upper_price)]

df['LogPrice'] = np.log(df['Price'])

global_mean = df['LogPrice'].mean()
stats = df.groupby('Address')['LogPrice'].agg(['mean','count'])
k = 20
stats['LocationScore'] = (stats['mean'] * stats['count'] + global_mean * k) / (stats['count'] + k)
df['LocationScore'] = df['Address'].map(stats['LocationScore']).fillna(global_mean)


features = ['LocationScore','Floor','Room','AreaPerRoom','Age','Elevator','Parking','Warehouse']
X = df[features]
y = df['LogPrice']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


kf = KFold(n_splits=5, shuffle=True, random_state=42)
mae_log, mae_price, mape, r2_scores = [], [], [], []

for train_idx, test_idx in kf.split(X_scaled):
    X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = LinearRegression()
    model.fit(X_train, y_train)
    pred_log = model.predict(X_test)
    pred_price = np.exp(pred_log)

    mae_log.append(mean_absolute_error(y_test, pred_log))
    mae_price.append(mean_absolute_error(np.exp(y_test), pred_price))
    mape.append(mean_absolute_percentage_error(np.exp(y_test), pred_price))
    r2_scores.append(r2_score(y_test, pred_log))

print(f"Average MAE (Log): {np.mean(mae_log):.4f}")
print(f"Average MAE (Price): {np.mean(mae_price):,.0f}")
print(f"Average MAPE (%): {np.mean(mape)*100:.2f}")
print(f"Average R2: {np.mean(r2_scores):.4f}")


final_model = LinearRegression()
final_model.fit(X_scaled, y)

joblib.dump(final_model, "../Artifacts/final_model_lr.pkl")
joblib.dump(scaler, "../Artifacts/scaler_lr.pkl")
joblib.dump(stats["LocationScore"].to_dict(), "../Artifacts/location_score.pkl")