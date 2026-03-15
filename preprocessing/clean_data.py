import pandas as pd

def load_and_clean_data(path):

    # Load only part of the dataset to avoid memory error
    df = pd.read_csv(path, low_memory=False, nrows=10000)

    # Keep required columns
    df = df[['Primary Type', 'Latitude', 'Longitude', 'Date']]

    # Remove missing values
    df = df.dropna()

    # Convert Date column
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')

    df = df.dropna(subset=['Date'])

    # Extract time features
    df['hour'] = df['Date'].dt.hour
    df['day'] = df['Date'].dt.dayofweek

    # Rename columns
    df.rename(columns={
        'Primary Type': 'crime_type',
        'Latitude': 'latitude',
        'Longitude': 'longitude'
    }, inplace=True)

    # Create location label
    df['location'] = df['latitude'].round(3).astype(str) + "_" + df['longitude'].round(3).astype(str)

    # Create risk level
    crime_counts = df['location'].value_counts()

    def get_risk(loc):
        if crime_counts[loc] > 100:
            return "High"
        elif crime_counts[loc] > 40:
            return "Medium"
        else:
            return "Low"

    df['risk_level'] = df['location'].apply(get_risk)

    return df