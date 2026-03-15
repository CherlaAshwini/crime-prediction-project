# crime-prediction-project
# Crime Prediction System

## Overview

The **Crime Prediction System** is a web-based application that analyzes historical crime data to identify patterns and predict potential crime risk levels in different areas.
The system uses data preprocessing, machine learning models, and graph-based hotspot detection to help visualize crime trends and identify high-risk zones.

This project includes a web dashboard that allows users to explore crime patterns and view predicted risk levels.

---

## Features

* Crime risk prediction using machine learning
* Crime hotspot detection using graph analysis
* Data preprocessing and cleaning
* Interactive web dashboard
* Visualization of crime trends
* Location-based crime analysis

---

## Technologies Used

### Backend

* Python
* Flask
* Pandas
* NumPy
* Scikit-learn
* NetworkX

### Frontend

* HTML
* CSS
* JavaScript

---

## Project Structure

crime-prediction-project/

```
model/
    train_model.py
    model.pkl

preprocessing/
    clean_data.py

graph/
    build_graph.py

templates/
    index.html
    dashboard.html

static/
    css/
    js/

app.py
requirements.txt
README.md
.gitignore
```

---

## Dataset

The dataset used in this project is large (about 1.7 GB) and cannot be uploaded to GitHub.

Download the dataset from the following link:

https://drive.google.com/file/d/102zcBosMJxd0cRey9_2o5HYGZ_5kKtzo/view?usp=drive_link


After downloading, place the dataset in the following location:

data/crime_data.csv

---

## Installation

Clone the repository

git clone https://github.com/CherlaAshwini/crime-prediction-project.git

Navigate to the project folder

cd crime-prediction-project

Install required dependencies

pip install -r requirements.txt

---

## Running the Application

Run the Flask application:

python app.py

Then open your browser and go to:

http://127.0.0.1:5000

---

## Future Improvements

* Real-time crime data integration
* Advanced deep learning models
* Interactive crime heatmaps
* Deployment on cloud platforms

---

## Author

Ashwini Cherla
Computer Science Student
