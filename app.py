import streamlit as st
import pickle

# Load ML Model
with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Page Configuration
st.set_page_config(
    page_title="AI Sentiment Analysis",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #020024 0%, #090979 35%, #000428 100%);
}

/* Hide Streamlit Menu */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Title */
.title {
    text-align: center;
    color: #00E5FF;
    font-size: 60px;
    font-weight: bold;
    text-shadow: 0px 0px 20px #00E5FF;
}

.subtitle {
    text-align: center;
    color: white;
    font-size: 22px;
    margin-bottom: 30px;
}

/* Glass Card */
.card {
    background: rgba(255,255,255,0.05);
    padding: 30px;
    border-radius: 20px;
    border: 1px solid rgba(0,229,255,0.3);
    backdrop-filter: blur(10px);
}

/* Text Area */
textarea {
    background-color: #08142c !important;
    color: white !important;
    border: 2px solid #00E5FF !important;
    border-radius: 15px !important;
    font-size: 18px !important;
}

/* Button */
.stButton > button {
    width: 100%;
    height: 60px;
    background: linear-gradient(90deg,#00E5FF,#4F46E5);
    color: black;
    font-size: 24px;
    font-weight: bold;
    border-radius: 15px;
    border: none;
    box-shadow: 0 0 20px #00E5FF;
}

.stButton > button:hover {
    background: linear-gradient(90deg,#4F46E5,#00E5FF);
    color: white;
}

/* Sentiment Cards */
.sentiment-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

.positive {
    border: 2px solid #00ff88;
    color: #00ff88;
    box-shadow: 0px 0px 15px #00ff88;
}

.negative {
    border: 2px solid #ff4d4d;
    color: #ff4d4d;
    box-shadow: 0px 0px 15px #ff4d4d;
}

.neutral {
    border: 2px solid #ffd700;
    color: #ffd700;
    box-shadow: 0px 0px 15px #ffd700;
}

</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    "<div class='title'>🧠 AI Sentiment Analysis</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Enter any sentence and let Machine Learning predict its sentiment</div>",
    unsafe_allow_html=True
)

# Input Card
st.markdown("<div class='card'>", unsafe_allow_html=True)

user_text = st.text_area(
    "Enter Text",
    height=180,
    placeholder="Type your sentence here..."
)

predict = st.button("🚀 Predict Sentiment")

st.markdown("</div>", unsafe_allow_html=True)

# Prediction
if predict:

    if user_text.strip():

        text_vector = vectorizer.transform([user_text])

        prediction = model.predict(text_vector)[0]

        st.markdown("## 🎯 Prediction Result")

        if prediction.lower() == "positive":
            st.markdown("""
            <div class='sentiment-box positive'>
            😊 POSITIVE SENTIMENT
            </div>
            """, unsafe_allow_html=True)

        elif prediction.lower() == "negative":
            st.markdown("""
            <div class='sentiment-box negative'>
            😔 NEGATIVE SENTIMENT
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class='sentiment-box neutral'>
            😐 NEUTRAL SENTIMENT
            </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='sentiment-box positive'>
    😊 Positive
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='sentiment-box negative'>
    😔 Negative
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='sentiment-box neutral'>
    😐 Neutral
    </div>
    """, unsafe_allow_html=True)

st.markdown(
    "<center><h4 style='color:white;'>Built with ❤️ using Streamlit & Machine Learning</h4></center>",
    unsafe_allow_html=True
)