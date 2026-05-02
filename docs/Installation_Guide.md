# Installation & Execution Guide

Follow these steps to run the Customer Churn Prediction project on your local machine.

## Prerequisites
- Python 3.9 or higher
- Git (optional, for cloning)

## Step 1: Create a Virtual Environment
A virtual environment isolates project dependencies so they don't conflict with other projects.

Open your terminal or command prompt in the project folder:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

## Step 2: Install Libraries
Install all required packages from the `requirements.txt` file.
```bash
pip install -r requirements.txt
```

## Step 3: Generate the Data
Because this uses synthetic data, you must generate the dataset first.
```bash
python src/data_generator.py
```
*Expected Output:* It will print "Generating 5000 synthetic customer records..." and save a CSV file in the `data/` folder.

## Step 4: Train the Machine Learning Model
Run the pipeline to preprocess the data, apply SMOTE, train XGBoost, and save the models.
```bash
python src/model.py
```
*Expected Output:* It will print evaluation metrics (Accuracy, ROC-AUC) and save `.pkl` and `.json` files in the `models/` folder.

## Step 5: Launch the Dashboard
Start the Streamlit application to visualize the results.
```bash
streamlit run app/main.py
```
*Expected Output:* A local web server will start. Open your browser to `http://localhost:8501` to view the interactive dashboard.
