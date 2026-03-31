import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- LOAD DATA ----------------
df = pd.read_csv("ITO_CPCB.csv", parse_dates=["datetimeLocal"])
results = pd.read_csv(".mlp_results.csv", parse_dates=["datetime"])

# Fix column names to match your dataset
df = df.rename(columns={
    "datetimeLocal": "datetime",
    "PM2.5": "pm25",
    "T2M": "temp",
    "RH2M": "humidity",
    "WS2M": "wind_speed",
    "PRECTOTCORR": "pressure"
})

df = df.sort_values("datetime")

# ---------------- BASIC SETTINGS ----------------
plt.rcParams["figure.figsize"] = (8,6)

# ---------------- 1(a) PM2.5 vs Time ----------------
plt.figure()
plt.plot(df["datetime"], df["pm25"], label="PM2.5 (µg/m³)")
plt.xlabel("Time")
plt.ylabel("PM2.5 Concentration (µg/m³)")
plt.title("PM2.5 vs Time (Detailed)")
plt.legend()
plt.tight_layout()
plt.savefig("pm25_time_detailed.png", dpi=300)
plt.show()

# Daily Avg
daily = df.resample("D", on="datetime").mean(numeric_only=True)

plt.figure()
plt.plot(daily.index, daily["pm25"], label="Daily Avg PM2.5")
plt.xlabel("Time")
plt.ylabel("PM2.5 Concentration (µg/m³)")
plt.title("Daily Average PM2.5")
plt.legend()
plt.tight_layout()
plt.savefig("pm25_daily.png", dpi=300)
plt.show()

# Monthly Avg
monthly = df.resample("M", on="datetime").mean(numeric_only=True)

plt.figure()
plt.plot(monthly.index, monthly["pm25"], label="Monthly Avg PM2.5")
plt.xlabel("Time")
plt.ylabel("PM2.5 Concentration (µg/m³)")
plt.title("Monthly Average PM2.5")
plt.legend()
plt.tight_layout()
plt.savefig("pm25_monthly.png", dpi=300)
plt.show()

# ---------------- EVENT FUNCTIONS ----------------
def mark_diwali(df):
    diwali_dates = [
        "2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20"
    ]
    df["diwali"] = df["datetime"].dt.date.astype(str).isin(diwali_dates)
    return df

def mark_crop_burning(df):
    df["month"] = df["datetime"].dt.month
    df["crop_burning"] = df["month"].isin([10,11])
    return df

def mark_winter(df):
    df["month"] = df["datetime"].dt.month
    df["winter"] = df["month"].isin([12,1,2])
    return df

df = mark_diwali(df)
df = mark_crop_burning(df)
df = mark_winter(df)

# ---------------- EVENT BAR FUNCTION ----------------
def plot_event_bar(event_col, title, filename):
    yearly = []
    for year in [2022, 2023, 2024, 2025]:
        temp = df[df["datetime"].dt.year == year]
        event_avg = temp[temp[event_col]]["pm25"].mean()
        non_event_avg = temp[~temp[event_col]]["pm25"].mean()
        yearly.append((event_avg, non_event_avg))

    x = np.arange(4)
    width = 0.35

    plt.figure()
    plt.bar(x - width/2, [y[0] for y in yearly], width, label="Event (orange)")
    plt.bar(x + width/2, [y[1] for y in yearly], width, label="Non-Event (blue)")

    plt.xticks(x, ["2022","2023","2024","2025"])
    plt.xlabel("Year")
    plt.ylabel("Avg PM2.5 (µg/m³)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()

# ---------------- 1(b)(c)(d) ----------------
plot_event_bar("diwali", "Diwali vs Rest PM2.5", "diwali.png")
plot_event_bar("crop_burning", "Crop Burning vs Rest PM2.5", "crop.png")
plot_event_bar("winter", "Winter vs Rest PM2.5", "winter.png")

# ---------------- 1(e) Scatter Plots ----------------
features = ["temp", "humidity", "wind_speed", "pressure"]

for f in features:
    plt.figure()

    plt.scatter(df[f], df["pm25"], alpha=0.3, label="Data Points")

    z = np.polyfit(df[f], df["pm25"], 1)
    p = np.poly1d(z)

    plt.plot(df[f], p(df[f]), color='red', linewidth=2, label="Trend Line")

    plt.xlabel(f"{f}")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.title(f"PM2.5 vs {f}")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"{f}_scatter.png", dpi=300)
    plt.show()

# ---------------- 2) Actual vs Predicted ----------------
plt.figure()
plt.plot(results["datetime"], results["y_true"], label="Actual (blue)")
plt.plot(results["datetime"], results["y_pred"], label="Predicted (orange)")
plt.xlabel("Time")
plt.ylabel("PM2.5 (µg/m³)")
plt.title("Actual vs Predicted (2025)")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_pred.png", dpi=300)
plt.show()

# ---------------- 3) Residual Plot ----------------
residuals = results["y_true"] - results["y_pred"]

plt.figure()
plt.scatter(results["y_pred"], residuals, alpha=0.3)
plt.axhline(0)
plt.xlabel("Predicted PM2.5 (µg/m³)")
plt.ylabel("Residuals (µg/m³)")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("residual.png", dpi=300)
plt.show()

# ---------------- 4) Error Distribution ----------------
plt.figure()
plt.hist(residuals, bins=50)
plt.xlabel("Error (µg/m³)")
plt.ylabel("Frequency")
plt.title("Error Distribution")
plt.tight_layout()
plt.savefig("error_dist.png", dpi=300)
plt.show()

# ---------------- 5) Model Comparison ----------------
models = ["CNN","LSTM","CNN-LSTM","BiLSTM","MLP"]
r2 = [0.7713,0.7794,0.7818,0.7787,0.9667]

plt.figure()
plt.bar(models, r2)
plt.xlabel("Models")
plt.ylabel("R² Score")
plt.title("Model Comparison")
plt.tight_layout()
plt.savefig("model_compare.png", dpi=300)
plt.show()

# ---------------- 6) Correlation Heatmap ----------------
plt.figure(figsize=(16,12))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    annot_kws={"size": 7},
    linewidths=0.5,
    square=True
)

plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)

plt.title("Correlation Heatmap", fontsize=16, pad=20)

# 🔥 KEY FIXES
plt.subplots_adjust(top=0.92, bottom=0.15, left=0.15, right=0.95)

plt.savefig("heatmap.png", dpi=300, bbox_inches='tight')
plt.show()