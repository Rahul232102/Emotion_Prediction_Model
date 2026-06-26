import streamlit as st
import joblib

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="AI Emotion Detector",
    page_icon="😊",
    layout="centered"

)


# =====================================
# LOAD MODEL FILES
# =====================================
model = joblib.load("emotion_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# =====================================
# EMOTION LABELS
# =====================================
emotion_labels = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy"
}

emotion_emoji = {
    "sadness": "😢",
    "anger": "😠",
    "love": "❤️",
    "surprise": "😲",
    "fear": "😨",
    "joy": "😊"
}

# =====================================
# CUSTOM CSS
# =====================================
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #e3f2fd, #ffffff);
}

/* Title */
.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #1565c0;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #555555;
    margin-bottom: 25px;
}

/* Input Box */
.stTextArea textarea {
    border-radius: 12px;
    font-size: 18px;
}

/* Button */
.stButton > button {
    width: 100%;
    height: 55px;
    font-size: 20px;
    font-weight: bold;
    border-radius: 12px;
}

/* Result Card */
.result-card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.15);
    margin-top: 20px;
}

/* Footer */
.footer {
    text-align: center;
    margin-top: 40px;
    font-size: 22px;
    font-weight: bold;
    color: #1565c0;
}

/* Divider */
hr {
    margin-top: 30px;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# TITLE
# =====================================
st.markdown(
    "<div class='title'>😊 AI Emotion Detector</div>",
    unsafe_allow_html=True
)
st.markdown(
    """
    <div class="footer">
        Built by Rahul Maurya
    </div>
    """,
    unsafe_allow_html=True
) 

st.markdown(
    "<div class='subtitle'>Detect emotions from your text using Machine Learning (Logistic Regression)</div>",
    
    unsafe_allow_html=True
)

# =====================================
# USER INPUT
# =====================================
user_text = st.text_area(
    "✍️ Enter Your Sentence",
    height=180,
    placeholder="Example: I am feeling very happy today..."
)

# =====================================
# PREDICT BUTTON
# =====================================
if st.button("🔍 Predict Emotion"):

    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:

        # Transform text
        text_vector = vectorizer.transform([user_text])

        # Predict
        prediction = model.predict(text_vector)[0]

        # Convert number to emotion word
        emotion = emotion_labels[int(prediction)]

        emoji = emotion_emoji[emotion]

        # Display result card
        st.markdown(
            f"""
            <div class="result-card">
                <h1>{emoji}</h1>
                <h2>Detected Emotion</h2>
                <h1 style="color:#1565c0;">{emotion.upper()}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("---")

        # Additional Details
        st.subheader("📊 Prediction Details")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Prediction Number",
                value=str(prediction)
            )

        with col2:
            st.metric(
                label="Emotion",
                value=emotion.upper()
            )

# =====================================
# EMOTION GUIDE
# =====================================
st.markdown("---")

st.subheader("🎭 Supported Emotions")

col1, col2, col3 = st.columns(3)

with col1:
    st.success("😊 JOY")
    st.error("😢 SADNESS")

with col2:
    st.warning("😨 FEAR")
    st.error("😠 ANGER")

with col3:
    st.success("❤️ LOVE")
    st.info("😲 SURPRISE")

# =====================================
# FOOTER
# =====================================
# st.markdown(
#     """
#     <div class="footer">
#         🚀 Built by Rahul Maurya
#     </div>
#     """,
#     unsafe_allow_html=True
# )