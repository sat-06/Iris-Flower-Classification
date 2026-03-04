import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import time
st.set_page_config(
    page_title="Iris AI Classifier",
    page_icon="🌸",
    layout="wide"
)
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css("style.css")
model = joblib.load("iris_model.pkl")
st.markdown('<div class="premium-title">🌸 Iris AI Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="premium-sub">Machine Learning Flower Prediction Dashboard</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
col1, col2 = st.columns(2, gap="large")
with col1:
    st.subheader("🌿 Input Features")

    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

    predict_btn = st.button("🔮 Predict Species", use_container_width=True)
with col2:
    st.subheader("🤖 Prediction Result")
    if predict_btn:
        with st.spinner("Analyzing flower features..."):
            time.sleep(1)
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        species_dict = {
            0: "Setosa 🌼",
            1: "Versicolor 🌷",
            2: "Virginica 🌺"
        }
        st.markdown(
            f'<div class="result-box">Predicted Species: {species_dict[prediction]}</div>',
            unsafe_allow_html=True
        )
        species_names = ["Setosa", "Versicolor", "Virginica"]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=species_names,
            y=probabilities,
            marker=dict(
                color=["#7b5cff", "#00C6FF", "#ff4ecd"],
                line=dict(color="rgba(255,255,255,0.2)", width=1)
            )
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis=dict(title="Species"),
            yaxis=dict(title="Probability", range=[0,1]),
            margin=dict(l=40, r=40, t=40, b=40),
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)
st.markdown("---")
st.caption("Built using Logistic Regression | Streamlit | Professional ML UI")