# GitHub Repository Setup Guide

To use this project as proof of your skills for internships and placements, your GitHub repository must look extremely professional.

## 1. Local Git Setup
In your project folder, run:
```bash
git init
```

Create a `.gitignore` file so you don't upload large or unnecessary files:
```text
venv/
__pycache__/
models/*.pkl
data/*.csv
.ipynb_checkpoints/
```
*Note: We ignore the CSV and PKL files because we want recruiters to see that you wrote scripts (`data_generator.py`) to generate them dynamically.*

## 2. Commit Your Code
```bash
git add .
git commit -m "Initial Commit: End-to-End Customer Churn Pipeline with XGBoost & Streamlit"
```

## 3. Create a GitHub Repository
1. Go to github.com and click **New Repository**.
2. Name it `Customer-Churn-Prediction`.
3. Add a short description: *"An industry-grade ML pipeline and interactive dashboard to predict and explain customer attrition."*
4. Do NOT initialize with a README (we already created one).

## 4. Push Your Code
Link your local folder to GitHub:
```bash
git remote add origin https://github.com/yourusername/Customer-Churn-Prediction.git
git branch -M main
git push -u origin main
```

## 5. Add Screenshots to README
Once your dashboard is running locally, take screenshots of the Home, Data Explorer, and Live Predictor tabs. 
- Upload them to an `images/` folder in your repo.
- Update the `README.md` to display these images so recruiters can see the dashboard without running the code.
