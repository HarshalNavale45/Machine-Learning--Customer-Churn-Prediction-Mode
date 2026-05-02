# Customer Churn Prediction: Technical & Business Explanation

## What is Customer Churn?
**Customer Churn** (or customer attrition) refers to the percentage of customers who stop using a company's product or service during a certain timeframe. 

### Simple Explanation
Imagine a subscription service like Netflix. If 100 people subscribe in January, and 5 people cancel their subscriptions by February, the churn rate for that month is 5%.

### Technical Explanation
From a data perspective, churn is a binary classification problem. Each customer is represented by a feature vector $X$ (comprising demographics, usage history, billing details). The target variable $y$ is a boolean indicating whether the customer remained active ($0$) or canceled ($1$).

## Why Churn Prediction is Important
Acquiring a new customer can cost five to twenty-five times more than retaining an existing one. Thus, predicting churn helps businesses:
1. **Reduce Customer Loss:** By identifying high-risk users *before* they leave.
2. **Improve Retention:** Proactively address issues (e.g., poor tech support, high bills).
3. **Increase Revenue:** Higher retention compounds over time leading to significantly higher Lifetime Value (LTV).
4. **Targeted Marketing:** Offer discounts and incentives *only* to those who actually need them, rather than blanket discounts that hurt margins.

## The Workflow
1. **Data Collection:** Gather historical data on customer behavior.
2. **Preprocessing:** Clean the data, scale numerical features, encode categorical features, and address class imbalance (since churners are usually a minority).
3. **Modeling:** Train a machine learning model (e.g., XGBoost) to learn patterns indicating churn risk.
4. **Prediction:** Run live customer data through the model to get a "churn probability" score.
5. **Business Action:** Integrate the predictions into a dashboard so retention teams can take action.

## Virtual Simulation Mechanics
Because real customer data is proprietary, this project uses **Synthetic Data Generation**.
- A Python script (`src/data_generator.py`) simulates realistic customer profiles.
- It introduces logical correlations: for example, customers on "Month-to-Month" contracts with high "Customer Service Calls" have an artificially elevated probability of churning.
- The machine learning model's job is to reverse-engineer these underlying rules from the generated data.
