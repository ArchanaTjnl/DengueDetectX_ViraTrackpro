import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess_data(csv_path):
    df = pd.read_csv(csv_path)
    
    # Handle missing values
    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col].fillna(df[col].median(), inplace=True)
        
    df.dropna(axis=0, inplace=True)  # Drop rows with missing categorical data
    
    # Encode categorical variables
    df = pd.get_dummies(df)
    
    # Normalize numeric features
    scaler = MinMaxScaler()
    df[df.columns] = scaler.fit_transform(df)
    
    # Separate features and target
    X = df.drop('Severity', axis=1)
    y = df['Severity']
    
    return train_test_split(X, y, test_size=0.3, random_state=42)