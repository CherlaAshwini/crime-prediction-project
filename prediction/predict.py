import joblib
import numpy as np

model = joblib.load("model/model.pkl")

def predict_risk(hour, day):

    input_data = np.array([[hour, day]])
    import pandas as pd

    input_data = pd.DataFrame([[hour,day]], columns=["hour","day"])

    prediction = model.predict(input_data)[0]
    

    probabilities = model.predict_proba(input_data)[0]

    risk_score = round(max(probabilities) * 100, 2)

    if prediction == 2:
        risk = "High"
    elif prediction == 1:
        risk = "Medium"
    else:
        risk = "Low"

    return risk, risk_score