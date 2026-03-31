import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout


files = ["ITO_CPCB.csv"]
# ["A.csv","B.csv","C.csv"] - we may use any no of files here :)

# Here we first load the data (single file ke liye not reuired)
dfs = []

for i, file in enumerate(files):
    temp = pd.read_csv(file)
    temp['station'] = i   # important for multi-station learning
    dfs.append(temp)

df = pd.concat(dfs, ignore_index=True)

df['datetimeLocal'] = pd.to_datetime(df['datetimeLocal'])
df = df.sort_values(['station','datetimeLocal'])
df['year'] = df['datetimeLocal'].dt.year

# Cyclic encoding jaruri hai for daw wise switch in hourly data.
def cyc(df, col, max_val):
    df[col+'_sin'] = np.sin(2*np.pi*df[col]/max_val)
    df[col+'_cos'] = np.cos(2*np.pi*df[col]/max_val)
    return df

df = cyc(df,'hour',24)
df = cyc(df,'month',12)
df = cyc(df,'day_of_week',7)

# Features here shown
features = [
    'PM10','NO2','CO','SO2',
    'T2M','WS2M','RH2M','PRECTOTCORR',
    'crop_burning','winter_inversion','diwali',
    'hour_sin','hour_cos',
    'month_sin','month_cos',
    'day_of_week_sin','day_of_week_cos',
    'station'   # helps model differentiate cities
]

target = 'PM2.5'

# We take year wise split instead of classic: 80/20 or 70/30
train = df[df['year'] < 2025].copy()
test = df[df['year'] == 2025].copy()

# axis scaling
scalerX = MinMaxScaler()
scalerY = MinMaxScaler()

train.loc[:, features] = scalerX.fit_transform(train[features])
test.loc[:, features] = scalerX.transform(test[features])

train.loc[:, target] = scalerY.fit_transform(train[[target]])
test.loc[:, target] = scalerY.transform(test[[target]])

# MLP MODEL MAKING
model = Sequential([
    Dense(128, activation='relu', input_shape=(len(features),)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# Training
history = model.fit(
    train[features], train[target],
    epochs=50,
    batch_size=64,
    validation_data=(test[features], test[target]),
    verbose=1
)

# Predictin
pred = model.predict(test[features])

# ---------------- FIX ADDED HERE ----------------

# Inverse transform to get actual PM2.5 values (µg/m³)
y_true_actual = scalerY.inverse_transform(test[[target]])
y_pred_actual = scalerY.inverse_transform(pred)

# Result Metrics (on actual scale)
r2 = r2_score(y_true_actual, y_pred_actual)
mae = mean_absolute_error(y_true_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_true_actual, y_pred_actual))

# ---------------- END FIX ----------------

print("\nMLP RESULTS:")
print("R2:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

# Plot
plt.figure(figsize=(12,5))
plt.plot(y_true_actual[:500], label="Actual (µg/m³)")
plt.plot(y_pred_actual[:500], label="Predicted (µg/m³)")
plt.legend()
plt.xlabel("Time Index")
plt.ylabel("PM2.5 (µg/m³)")
plt.title("Actual vs Predicted PM2.5 (MLP)")
plt.tight_layout()
plt.show()

# Loss curve
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Training vs Validation Loss")
plt.show()

# # Feature analysis (scatter plots)
# analysis_features = [
#     'T2M','WS2M','RH2M','PRECTOTCORR',
#     'crop_burning','winter_inversion','diwali'
# ]

# for f in analysis_features:
#     plt.figure(figsize=(5,4))
#     plt.scatter(df[f], df['PM2.5'], alpha=0.2)
#     plt.xlabel(f)
#     plt.ylabel("PM2.5")
#     plt.title(f"PM2.5 vs {f}")
#     plt.show()



# Saving for Analysis


# Save predictions with datetime
results_df = pd.DataFrame({
    "datetime": test['datetimeLocal'].values,
    "y_true": y_true_actual.flatten(),
    "y_pred": y_pred_actual.flatten()
})

results_df.to_csv("mlp_results.csv", index=False)

# Save metrics
import json

metrics = {
    "R2": float(r2),
    "MAE": float(mae),
    "RMSE": float(rmse)
}

with open("mlp_metrics.json", "w") as f:
    json.dump(metrics, f)

print("Results and metrics saved successfully.")