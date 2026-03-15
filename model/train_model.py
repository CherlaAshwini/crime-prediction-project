import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

from preprocessing.clean_data import load_and_clean_data


def train_model():

    print("Loading dataset...")

    df = load_and_clean_data("data/crime_data.csv")

    print("Dataset loaded:", df.shape)

    location_counts = df['location'].value_counts()

    def risk_label(loc):
        count = location_counts.get(loc, 0)

        if count >= 15:
            return 2
        elif count >= 8:
            return 1
        else:
            return 0

    df['risk'] = df['location'].apply(risk_label)

    X = df[['hour', 'day']]
    y = df['risk']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100)

    print("Training model...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\nModel Evaluation Results")
    print("-----------------------")
    print("Accuracy :", round(accuracy*100,2), "%")
    print("Precision:", round(precision*100,2), "%")
    print("Recall   :", round(recall*100,2), "%")
    print("F1 Score :", round(f1*100,2), "%")

    joblib.dump(model, "model/model.pkl")

    print("\nModel trained and saved successfully.")


if __name__ == "__main__":
    train_model()