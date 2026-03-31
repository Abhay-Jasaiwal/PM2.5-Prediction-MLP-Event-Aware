import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(".csv")   # Put the file to check PM2.5 distribution over years
df['datetimeLocal'] = pd.to_datetime(df['datetimeLocal'])

# Extract year
df['year'] = df['datetimeLocal'].dt.year

years = [2022, 2023, 2024, 2025]

for year in years:
    data = df[df['year'] == year]
    
    plt.figure(figsize=(12,4))
    plt.plot(data['datetimeLocal'], data['PM2.5'])
    
    plt.title(f"PM2.5 Trend - {year}")
    plt.xlabel("Time")
    plt.ylabel("PM2.5")
    
    plt.tight_layout()
    plt.show()
    
features = ['T2M', 'WS2M', 'RH2M', 'PRECTOTCORR']

for feature in features:
    plt.figure(figsize=(6,4))
    plt.scatter(df[feature], df['PM2.5'], alpha=0.3)
    
    plt.xlabel(feature)
    plt.ylabel("PM2.5")
    plt.title(f"PM2.5 vs {feature}")
    
    plt.tight_layout()
    plt.show()
    
    
def plot_event_comparison(df, event_col, title):
    years = [2022, 2023, 2024, 2025]
    
    event_avg = []
    non_event_avg = []
    
    for year in years:
        data = df[df['year'] == year]
        
        event = data[data[event_col] == 1]['PM2.5'].mean()
        non_event = data[data[event_col] == 0]['PM2.5'].mean()
        
        event_avg.append(event)
        non_event_avg.append(non_event)
    
    x = range(len(years))
    
    plt.figure(figsize=(8,5))
    plt.bar(x, event_avg, width=0.4, label='Event', align='center')
    plt.bar(x, non_event_avg, width=0.4, label='Non-Event', align='edge')
    
    plt.xticks(x, years)
    plt.xlabel("Year")
    plt.ylabel("Average PM2.5")
    plt.title(title)
    
    plt.legend()
    plt.tight_layout()
    plt.show()
    
plot_event_comparison(df, 'diwali', "Diwali vs Normal Days")
plot_event_comparison(df, 'winter_inversion', "Winter Inversion vs Normal Days")
plot_event_comparison(df, 'crop_burning', "Crop Burning vs Normal Days")