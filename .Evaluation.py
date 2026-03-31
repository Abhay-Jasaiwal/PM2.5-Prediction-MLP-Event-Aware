import numpy as np
import matplotlib.pyplot as plt

models = ['CNN', 'LSTM', 'CNN-LSTM', 'BiLSTM', 'Flexible MLP']

r2 = [0.7713, 0.7794, 0.7818, 0.7787, 0.9667]
mae = [0.0333, 0.0299, 0.0296, 0.0292, 0.0153]
rmse = [0.0554, 0.0544, 0.0541, 0.0545, 0.0211]

x = np.arange(len(models))
width = 0.25

plt.figure()

plt.bar(x - width, r2, width, label='R²')
plt.bar(x, mae, width, label='MAE')
plt.bar(x + width, rmse, width, label='RMSE')

plt.xlabel("Models")
plt.ylabel("Values")
plt.title("Model Performance Comparison")
plt.xticks(x, models, rotation=30)
plt.legend()

plt.tight_layout()
plt.show()