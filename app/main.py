import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import json
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from streamlit_lottie import st_lottie
import requests

# Set Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
def load_css():
    css_path = os.path.join(os.path.dirname(__file__), 'assets', 'style.css')
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Utility to load lottie animations
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

# Load models and data safely
@st.cache_resource
def load_assets():
    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'customer_churn_data.csv')
    
    try:
        model = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        le = joblib.load(os.path.join(models_dir, 'label_encoder.pkl'))
        feature_cols = joblib.load(os.path.join(models_dir, 'feature_columns.pkl'))
        explainer = joblib.load(os.path.join(models_dir, 'shap_explainer.pkl'))
        
        with open(os.path.join(models_dir, 'metrics.json')) as f:
            metrics = json.load(f)
            
        df = pd.read_csv(data_path)
        
        return model, scaler, le, feature_cols, explainer, metrics, df
    except Exception as e:
        return None, None, None, None, None, None, None

model, scaler, le, feature_cols, explainer, metrics, df = load_assets()

# Sidebar Navigation
st.sidebar.title("🔮 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Data Explorer", "🧠 Model Insights", "🔮 Live Predictor", "📈 Business Strategy"])

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("Advanced Customer Churn Prediction System built with XGBoost, SHAP, and Streamlit. Now featuring a Premium Glassmorphism UI.")

# Pre-load Lotties
lottie_home = load_lottieurl("https://lottie.host/9f506e06-5384-486a-8b9a-4e3f360e6490/P25m83050C.json")
lottie_data = load_lottieurl("https://lottie.host/8c52086c-0e78-43bb-a808-012ab6297298/43X40r8c5A.json")
lottie_model = load_lottieurl("https://lottie.host/801aebdd-65b3-4f9d-8c4d-df7e7428f522/M3Q6R4mG6y.json")
lottie_success = load_lottieurl("https://lottie.host/170701eb-2b81-42ab-b198-d10fb9d08e9a/3B0Vq1O11f.json")
lottie_warning = load_lottieurl("https://lottie.host/318e24c6-e630-4e78-ba65-fba4fa93fcc2/D1M0W4l84Q.json")


# Page: Home
if page == "🏠 Home":
    st.markdown("<h1 class='main-header'>Customer Churn Prediction Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Industry-ready Machine Learning pipeline to identify at-risk customers and optimize retention strategies.</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Welcome to the Churn Intelligence Dashboard
        This application utilizes advanced machine learning techniques (XGBoost) combined with Explainable AI (SHAP) to not only predict *which* customers will churn, but also explain *why*.
        
        **Key Features:**
        - **Data Explorer:** Visualize synthetic customer data distributions with 3D scatter plots and heatmaps.
        - **Model Insights:** View automated performance metrics and global feature importance.
        - **Live Predictor:** Input customer parameters and get real-time churn probability with SHAP waterfall explanations and radar profiling.
        - **Business Strategy:** Formulate retention plans based on model insights.
        """)
        
    with col2:
        if lottie_home:
            st_lottie(lottie_home, height=250, key="home_anim")
            
    if df is not None:
        st.markdown("### Quick Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Customers", f"{len(df):,}")
        churn_rate = (df['Churn'] == 'Yes').mean() * 100
        m2.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
        m3.metric("Avg Monthly Charges", f"${df['MonthlyCharges'].mean():.2f}")
        m4.metric("Avg Tenure", f"{df['Tenure'].mean():.1f} months")

# Page: Data Explorer
elif page == "📊 Data Explorer":
    col1, col2 = st.columns([3,1])
    with col1:
        st.markdown("<h1 class='main-header'>Data Explorer</h1>", unsafe_allow_html=True)
    with col2:
        if lottie_data:
             st_lottie(lottie_data, height=100, key="data_anim")
    
    if df is not None:
        with st.expander("🔍 View Raw Dataset", expanded=False):
            st.dataframe(df.head(50), use_container_width=True)
            
        st.markdown("---")
        
        tab1, tab2, tab3 = st.tabs(["📊 Distributions", "🌐 3D Interactions", "🌡️ Correlations"])
        
        with tab1:
            st.markdown("### Feature Distributions by Churn")
            d_col1, d_col2 = st.columns(2)
            
            with d_col1:
                fig = px.pie(df, names='Churn', hole=0.4, color_discrete_sequence=['#00f2fe', '#ff0844'], title="Churn Ratio")
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
                
            with d_col2:
                fig_box = px.box(df, x="Churn", y="Tenure", color="Churn", color_discrete_map={'Yes': '#ff0844', 'No': '#00f2fe'}, title="Tenure Distribution")
                fig_box.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_box, use_container_width=True)
                
            fig_hist = px.histogram(df, x="ContractType", color="Churn", barmode="group",
                               color_discrete_map={'Yes': '#ff0844', 'No': '#00f2fe'}, title="Contract Type Impact on Churn")
            fig_hist.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_hist, use_container_width=True)
            
        with tab2:
            st.markdown("### 3D Customer Landscape")
            st.info("Explore the multidimensional relationship between Tenure, Monthly Charges, and Total Charges.")
            fig_3d = px.scatter_3d(df, x='Tenure', y='MonthlyCharges', z='TotalCharges', color='Churn',
                                  color_discrete_map={'Yes': '#ff0844', 'No': '#00f2fe'},
                                  opacity=0.7, size_max=5)
            fig_3d.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, b=0, t=0))
            st.plotly_chart(fig_3d, use_container_width=True)
            
        with tab3:
            st.markdown("### Correlation Heatmap (Numerical Features)")
            num_df = df.select_dtypes(include=['int64', 'float64'])
            corr = num_df.corr()
            fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="Viridis")
            fig_corr.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_corr, use_container_width=True)
            
    else:
        st.warning("Data not found. Please run the data generator first.")

# Page: Model Insights
elif page == "🧠 Model Insights":
    col1, col2 = st.columns([3,1])
    with col1:
        st.markdown("<h1 class='main-header'>Model Performance & Insights</h1>", unsafe_allow_html=True)
    with col2:
        if lottie_model:
            st_lottie(lottie_model, height=100, key="model_anim")
    
    if metrics is not None and model is not None:
        st.markdown("### Key Performance Indicators")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c2.metric("Precision", f"{metrics['precision']:.4f}")
        c3.metric("Recall", f"{metrics['recall']:.4f}")
        c4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        
        st.markdown("---")
        
        st.markdown("### Global Feature Importance")
        st.info("The chart below illustrates which features the XGBoost model considers most important for predicting churn globally.")
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        top_n = 15
        
        top_features = [feature_cols[i] for i in indices[:top_n]]
        top_importances = importances[indices[:top_n]]
        
        fig_imp = px.bar(x=top_importances, y=top_features, orientation='h', 
                         color=top_importances, color_continuous_scale="Tealgrn",
                         title="Top Predictive Features")
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'}, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_imp, use_container_width=True)
        
    else:
        st.warning("Model metrics not found. Please run the training script first.")

# Page: Live Predictor
elif page == "🔮 Live Predictor":
    st.markdown("<h1 class='main-header'>Live Churn Predictor</h1>", unsafe_allow_html=True)
    st.markdown("Enter customer details below to predict their likelihood of churning and see exactly **why**.")
    
    if model is not None and explainer is not None:
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=35)
                gender = st.selectbox("Gender", ['Male', 'Female'])
                location = st.selectbox("Location", ['Urban', 'Suburban', 'Rural'])
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
                
            with col2:
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=200.0, value=65.0)
                total_charges = st.number_input("Total Charges ($)", min_value=10.0, max_value=10000.0, value=780.0)
                contract_type = st.selectbox("Contract Type", ['Month-to-Month', 'One Year', 'Two Year'])
                internet_service = st.selectbox("Internet Service", ['Fiber Optic', 'DSL', 'No'])
                
            with col3:
                tech_support = st.selectbox("Tech Support", ['Yes', 'No'])
                streaming_tv = st.selectbox("Streaming TV", ['Yes', 'No'])
                streaming_movies = st.selectbox("Streaming Movies", ['Yes', 'No'])
                payment_method = st.selectbox("Payment Method", ['Electronic Check', 'Mailed Check', 'Bank Transfer', 'Credit Card'])
                customer_service_calls = st.number_input("Customer Service Calls", min_value=0, max_value=10, value=1)
                
            submit = st.form_submit_button("🔮 Analyze & Predict")
            
        if submit:
            # Create a dataframe for the input
            input_data = {
                'Age': [age], 'Gender': [gender], 'Location': [location],
                'Tenure': [tenure], 'MonthlyCharges': [monthly_charges], 'TotalCharges': [total_charges],
                'ContractType': [contract_type], 'InternetService': [internet_service],
                'TechSupport': [tech_support], 'StreamingTV': [streaming_tv],
                'StreamingMovies': [streaming_movies], 'PaymentMethod': [payment_method],
                'CustomerServiceCalls': [customer_service_calls]
            }
            input_df = pd.DataFrame(input_data)
            
            # Preprocess the input
            categorical_cols = input_df.select_dtypes(include=['object']).columns
            numerical_cols = input_df.select_dtypes(include=['int64', 'float64']).columns
            
            input_encoded = pd.get_dummies(input_df, columns=categorical_cols)
            
            # Align with training features
            for col in feature_cols:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
            input_encoded = input_encoded[feature_cols]
            
            # Scale numerical features
            input_encoded[numerical_cols] = scaler.transform(input_encoded[numerical_cols])
            
            # Predict
            prob = model.predict_proba(input_encoded)[0][1]
            pred = model.predict(input_encoded)[0]
            
            st.markdown("---")
            st.markdown("<h2 style='text-align: center;'>Prediction Results</h2>", unsafe_allow_html=True)
            
            res_col1, res_col2, res_col3 = st.columns([1, 1.5, 1])
            
            with res_col1:
                st.markdown("<br>", unsafe_allow_html=True)
                if prob > 0.5:
                    st.error(f"🚨 High Risk of Churn! \nProbability: {prob*100:.1f}%")
                    if lottie_warning:
                        st_lottie(lottie_warning, height=150, key="warn")
                else:
                    st.success(f"✅ Low Risk of Churn. \nProbability: {prob*100:.1f}%")
                    if lottie_success:
                        st_lottie(lottie_success, height=150, key="success")
                    
            with res_col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    title = {'text': "Churn Probability %", 'font': {'color': 'white'}},
                    number = {'font': {'color': 'white'}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickcolor': "white"},
                        'bar': {'color': "#00f2fe"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'steps' : [
                            {'range': [0, 40], 'color': "rgba(46, 204, 113, 0.4)"},
                            {'range': [40, 70], 'color': "rgba(241, 196, 15, 0.4)"},
                            {'range': [70, 100], 'color': "rgba(231, 76, 60, 0.4)"}],
                    }
                ))
                fig_gauge.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            with res_col3:
                # Radar Chart for Customer Profile compared to standard
                categories = ['Age', 'Tenure', 'MonthlyCharges', 'CustomerServiceCalls']
                
                # Normalize values for radar
                def norm_val(val, min_v, max_v):
                    return (val - min_v) / (max_v - min_v) if max_v > min_v else 0
                    
                radar_vals = [
                    norm_val(age, 18, 100),
                    norm_val(tenure, 0, 72),
                    norm_val(monthly_charges, 10, 200),
                    norm_val(customer_service_calls, 0, 10)
                ]
                
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=radar_vals,
                    theta=categories,
                    fill='toself',
                    name='Current Customer',
                    line_color='#00f2fe'
                ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=False, range=[0, 1]), bgcolor='rgba(0,0,0,0)'),
                    showlegend=False,
                    paper_bgcolor='rgba(0,0,0,0)',
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20)
                )
                st.plotly_chart(fig_radar, use_container_width=True)
                
            st.markdown("### Why? (SHAP Explanation)")
            st.info("The Waterfall chart below shows how each feature contributed to pushing the churn probability higher (red) or lower (blue) from the base rate.")
            
            # Generate SHAP waterfall
            try:
                # Get SHAP values for the single instance
                shap_values = explainer(input_encoded)
                
                # Create matplotlib figure
                fig_shap, ax = plt.subplots(figsize=(10, 5))
                # SHAP plots customize matplotlib, need to adjust background
                fig_shap.patch.set_facecolor('#0e1117')
                ax.set_facecolor('#0e1117')
                
                shap.plots.waterfall(shap_values[0], show=False)
                
                # Adjust text color for dark mode
                plt.gca().tick_params(colors='white')
                plt.gca().xaxis.label.set_color('white')
                plt.gca().yaxis.label.set_color('white')
                
                st.pyplot(fig_shap)
            except Exception as e:
                st.error(f"Could not generate SHAP visualization: {str(e)}")
                
    else:
        st.warning("Model or Explainer not loaded properly.")

# Page: Business Strategy
elif page == "📈 Business Strategy":
    st.markdown("<h1 class='main-header'>Business Strategy & Actions</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    <div style='background: rgba(255,255,255,0.05); padding: 2rem; border-radius: 12px; backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.1);'>
    <h3>Targeted Marketing & Retention Programs</h3>
    Based on model insights, here are actionable strategies to reduce churn and maximize Customer Lifetime Value (CLV):
    
    <ol>
        <li style='margin-bottom: 10px;'><b>High-Risk Contract Conversions:</b> <i>Month-to-Month Contracts</i> show the highest churn risk. <b>Action:</b> Offer a 10% discount for the first 3 months to upgrade to an annual plan.</li>
        <li style='margin-bottom: 10px;'><b>Service Recovery:</b> High <i>Customer Service Calls</i> strongly indicate dissatisfaction. <b>Action:</b> Automatically flag accounts with >3 calls for a courtesy check-in by a senior retention specialist.</li>
        <li style='margin-bottom: 10px;'><b>Value Bundling:</b> Customers with <i>Fiber Optic but No Tech Support</i> often churn due to unhandled technical frustration. <b>Action:</b> Bundle basic tech support at a reduced rate for these users.</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("💡 **Pro Tip:** Use the 'Live Predictor' to test different scenarios (e.g., changing a contract type from Month-to-Month to One Year) to see exactly how the churn probability decreases for a specific user.")
