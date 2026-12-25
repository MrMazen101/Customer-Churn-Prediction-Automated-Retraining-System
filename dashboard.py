import os

import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("CHURN_API_URL", "http://localhost:8000").rstrip("/") + "/predict"

# Page setup
st.set_page_config(page_title="Churn Prediction", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.write("Enter customer details below to predict the probability of churn.")

# Input form
col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
    geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=18, max_value=100, value=40)
    tenure = st.number_input("Tenure (Years)", min_value=0, max_value=10, value=5)

with col2:
    balance = st.number_input("Balance ($)", min_value=0.0, value=50000.0)
    num_products = st.number_input("Number of Products", min_value=1, max_value=4, value=2)
    has_crcard = st.selectbox("Has Credit Card?", [1, 0])
    is_active = st.selectbox("Is Active Member?", [1, 0])
    estimated_salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=60000.0)

# Prediction
if st.button("🔮 Predict Churn Risk"):
    customer_data = {
        "CreditScore": credit_score, "Geography": geography, "Gender": gender, "Age": age,
        "Tenure": tenure, "Balance": balance, "NumOfProducts": num_products,
        "HasCrCard": has_crcard, "IsActiveMember": is_active, "EstimatedSalary": estimated_salary
    }
    
    
    try:
        response = requests.post(API_URL, json=customer_data, timeout=15)
        if response.status_code == 200:
            result = response.json()
            churn_prob = result['churn_probability'] * 100
            risk_segment = result['risk_segment']
            
            st.divider()
            st.subheader("Prediction Results:")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.write("<br><br>", unsafe_allow_html=True)
                if "Low" in risk_segment:
                    st.success(f"✅ {risk_segment} (Churn Probability: {churn_prob:.2f}%)")
                elif "Medium" in risk_segment:
                    st.warning(f"⚠️ {risk_segment} (Churn Probability: {churn_prob:.2f}%)")
                else:
                    st.error(f"🚨 {risk_segment} (Churn Probability: {churn_prob:.2f}%)")
            
            with res_col2:
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number", value = churn_prob,
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'thickness': 0},  # the marker shows the value
                        'steps': [
                            {'range': [0, 30], 'color': "#00cc96"},
                            {'range': [30, 60], 'color': "#ffa15a"},
                            {'range': [60, 100], 'color': "#ef553b"}
                        ],
                        'threshold': {'line': {'color': "white", 'width': 6}, 'thickness': 1, 'value': churn_prob}
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

            # Rule-based suggestions, chosen from the predicted risk
            st.divider()
            st.subheader("Suggested retention action")
            if churn_prob >= 60:
                st.markdown("Assign a relationship manager and make a personal retention offer.")
            elif churn_prob >= 30:
                st.markdown(f"Send a personalised offer based on the customer's {num_products} product(s).")
            else:
                st.markdown("No immediate action needed.")

        else:
            st.error(f"Error from API: {response.text}")
    except requests.RequestException as e:
        st.error(f"Could not reach the API: {e}")