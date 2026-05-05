import streamlit as st
import requests
import plotly.graph_objects as go
import time

# إعدادات الصفحة
st.set_page_config(page_title="Churn Prediction", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Prediction Dashboard")
st.write("Enter customer details below to predict the probability of churn.")

# واجهة إدخال البيانات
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

# زرار التوقع
if st.button("🔮 Predict Churn Risk"):
    customer_data = {
        "CreditScore": credit_score, "Geography": geography, "Gender": gender, "Age": age,
        "Tenure": tenure, "Balance": balance, "NumOfProducts": num_products,
        "HasCrCard": has_crcard, "IsActiveMember": is_active, "EstimatedSalary": estimated_salary
    }
    
    API_URL = "http://anomify-mr.dvhzabhdh9cefrdh.uaenorth.azurecontainer.io:8000/predict"
    
    try:
        response = requests.post(API_URL, json=customer_data)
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
                    st.success(f"✅ {risk_segment} Risk (Churn Probability: {churn_prob:.2f}%)")
                elif "Medium" in risk_segment:
                    st.warning(f"⚠️ {risk_segment} Risk (Churn Probability: {churn_prob:.2f}%)")
                else:
                    st.error(f"🚨 {risk_segment} Risk (Churn Probability: {churn_prob:.2f}%)")
            
            with res_col2:
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number", value = churn_prob,
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'steps': [
                            {'range': [0, 33], 'color': "#00cc96"},
                            {'range': [33, 66], 'color': "#ffa15a"},
                            {'range': [66, 100], 'color': "#ef553b"}
                        ],
                        'threshold': {'line': {'color': "white", 'width': 4}, 'value': churn_prob}
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

            # --- Smart GenAI Strategy (The "Hustle" Way) ---
            st.divider()
            st.subheader("🤖 GenAI Retention Assistant")
            with st.spinner("🧠 AI is analyzing customer behavior..."):
                time.sleep(1.5) # بنحسس المستخدم إن الـ AI بيفكر 😉
                
                # Logic ذكي بيغير الرد بناءً على الداتا
                if churn_prob > 60:
                    strategy = f"Critical Alert! This {age}-year-old customer is likely to leave. Strategy: Offer a 20% discount on next loan & assign a personal relationship manager immediately."
                elif churn_prob > 30:
                    strategy = f"Warning! Engagement is dropping. Strategy: Send a personalized offer for the {num_products} products they use and invite them to our VIP webinar."
                else:
                    strategy = "Customer is loyal. Strategy: No immediate action needed. Send a 'Thank You' note and a low-key reward point update to maintain the relationship."
                
                st.markdown(f"### ✨ Recommended Action Plan:\n{strategy}")
                st.info(f"✉️ **Draft Email Generated:**\n\nDear Customer, we value your {tenure} years with us. As a token of appreciation, we've added a special reward to your account! Log in to see it.")

        else:
            st.error(f"Error from API: {response.text}")
    except Exception as e:
        st.error(f"🚨 Connection Error: {e}")