import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import gc

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, LSTM, Dropout


files = ["ITO_CPCB.csv"]
# ["A.csv","B.csv","C.csv"] etc.

# Data Loading
dfs = []

for i, file in enumerate(files):
    df_temp = pd.read_csv(file)
    df_temp['station'] = i
    dfs.append(df_temp)

df = pd.concat(dfs, ignore_index=True)

df['datetimeLocal'] = pd.to_datetime(df['datetimeLocal'])
df = df.sort_values(['station','datetimeLocal'])
df['year'] = df['datetimeLocal'].dt.year

# yahan cyclic encoding jaruri hai, for day wise switch :)
def cyc(df, col, max_val):
    df[col+'_sin'] = np.sin(2*np.pi*df[col]/max_val)
    df[col+'_cos'] = np.cos(2*np.pi*df[col]/max_val)
    return df

df = cyc(df,'hour',24)
df = cyc(df,'month',12)
df = cyc(df,'day_of_week',7)

# features
features = [
    'PM10','NO2','CO','SO2',
    'T2M','WS2M','RH2M','PRECTOTCORR',
    'crop_burning','winter_inversion','diwali',
    'hour_sin','hour_cos',
    'month_sin','month_cos',
    'day_of_week_sin','day_of_week_cos',
    'station'
]

target = 'PM2.5'

# Scaling
scalerX = MinMaxScaler()
scalery = MinMaxScaler()

df[features] = scalerX.fit_transform(df[features])
df[[target]] = scalery.fit_transform(df[[target]])

# MEMORY OPTIMIZATION
df[features] = df[features].astype(np.float32)
df[target] = df[target].astype(np.float32)

# year wise split we'll use instead of classic: 80/20 or 70/30
train = df[df['year'] < 2025]
test = df[df['year'] == 2025]

# Sequence creation for multiple stations
def seq(df, step=24):
    X, y = [], []
    
    for st in df['station'].unique():
        d = df[df['station'] == st].reset_index(drop=True)
        
        data_X = d[features].values
        data_y = d[target].values
        
        for i in range(len(d) - step):
            X.append(data_X[i:i+step])
            y.append(data_y[i+step])
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

gc.collect()

X_train, y_train = seq(train)
X_test, y_test = seq(test)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# CNN-LSTM Hybrid MODEL
model = Sequential([
    Conv1D(64, 3, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])),
    MaxPooling1D(2),
    
    Conv1D(32, 3, activation='relu'),
    
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    
    Dense(64, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# Training
history = model.fit(
    X_train, y_train,
    epochs=30,   # 🔥 critical
    batch_size=64,
    validation_data=(X_test, y_test),
    verbose=1
)


pred = model.predict(X_test) # predictin

# Results metrics
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("\nCNN-LSTM RESULTS:")
print("R2:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

# Plots
plt.figure(figsize=(12,5))
plt.plot(y_test[:500], label="Actual")
plt.plot(pred[:500], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted PM2.5 (CNN-LSTM)")
plt.show()

# Loss curve
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Training vs Validation Loss")
plt.show()

# # feature plots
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