# Career & Proof Strategy for Students

To leverage this project for Data Science, Business Analytics, or ML internships, follow this day-by-day strategy.

### Day 1: Code Understanding
- Read through `src/data_generator.py` and understand how the synthetic data is created.
- Read through `src/preprocessing.py` and understand what `StandardScaler` and `SMOTE` do.
- Be prepared to answer: *"Why did you use SMOTE?"* (Answer: To handle class imbalance because churned customers are the minority, which biases the model).

### Day 2: Advanced Concepts
- Research XGBoost. Understand why it's a powerful gradient boosting algorithm.
- Research SHAP (SHapley Additive exPlanations). 
- Be prepared to answer: *"Why XGBoost over Logistic Regression?"* (Answer: It captures complex non-linear relationships). *"Why SHAP?"* (Answer: In business, accuracy isn't enough; stakeholders need to know *why* a customer will churn to take action).

### Day 3: UI and Presentation
- Run the Streamlit app. Play with the "Live Predictor" by changing inputs.
- Notice how changing the contract from "Month-to-Month" to "Two Year" drastically lowers the churn risk.
- Take 3 high-quality screenshots of the dashboard.

### Day 4: LinkedIn Showcase
- Post about your project on LinkedIn.
- **Hook:** "Customer Retention is cheaper than Customer Acquisition. I just built an End-to-End Machine Learning Pipeline to predict Customer Churn."
- **Body:** Mention XGBoost, SHAP, and Streamlit. Explain the *business value*.
- **Media:** Attach a short screen-recording (video) of you using the interactive Streamlit dashboard.

### Day 5: Resume Update
Add this bullet point to your resume under Projects:
**Customer Churn Intelligence Dashboard** | *Python, XGBoost, Streamlit, SHAP*
- Engineered an end-to-end ML pipeline with synthetic data to predict subscription cancellations, addressing class imbalance using SMOTE.
- Deployed a highly interactive Streamlit dashboard featuring Explainable AI (SHAP) to translate model predictions into actionable business retention strategies.
