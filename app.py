import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# Load trained model
with open("sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page settings
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

# Title
st.title("😊 Sentiment Analysis of Reviews")

st.write(
    "This AI model predicts whether a review is Positive or Negative."
)

# Sidebar
st.sidebar.title("Project Information")

st.sidebar.info(
    "Built using Python, Machine Learning, NLP and Streamlit."
)

# Example reviews
examples = [
    "This product is amazing",
    "Worst experience ever",
    "Very happy with the quality",
    "Bad service"
]

selected = st.selectbox(
    "Choose Example Review",
    examples
)

# User input
review = st.text_area(
    "Enter Your Review",
    selected
)

# Analyze button
if st.button("Analyze Sentiment"):

    prediction = model.predict([review])[0]

    probability = model.predict_proba([review]).max()

    st.subheader("Prediction Result")

    # Positive
    if prediction == "positive":

        st.success("Positive Review 😊")

    # Negative
    else:

        st.error("Negative Review 😞")

    # Confidence score
    st.write(
        f"Confidence Score: {probability:.2f}"
    )

    # Progress bar
    st.progress(int(probability * 100))

    # Pie chart
    sentiments = ["Positive", "Negative"]

    values = [
        probability,
        1 - probability
    ]

    fig, ax = plt.subplots()

    ax.pie(
        values,
        labels=sentiments,
        autopct='%1.1f%%'
    )

    st.pyplot(fig)

    # Store history
    if "history" not in st.session_state:

        st.session_state.history = []

    st.session_state.history.append({
        "Review": review,
        "Prediction": prediction,
        "Confidence": round(probability, 2)
    })

# Display history
if "history" in st.session_state:

    st.subheader("Prediction History")

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(history_df)

    # Download CSV
    csv = history_df.to_csv(index=False)

    st.download_button(
        "Download Results",
        csv,
        "results.csv",
        "text/csv"
    )