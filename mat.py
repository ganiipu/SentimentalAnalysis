# streamlit_app.py

import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import pandas as pd

# Load model and tokenizer
model_name = "ganiipu/sentimental"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# Define the class labels
class_labels = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise"
}

# Function to make predictions
def predict(text):
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)
    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=1).detach().numpy()[0]
    predicted_class = torch.argmax(logits, dim=1).item()
    return class_labels[predicted_class], probabilities

# Streamlit UI
st.set_page_config(page_title="Subhash's Emotion Classifier", page_icon="😄")
st.markdown("<h1 style='text-align:center; color:purple;'>Subhash's Emotion Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Enter some text and discover the emotion with confidence percentages!</p>", unsafe_allow_html=True)

# Input area
user_input = st.text_area("Type your text here...", height=150)

# Buttons
col1, col2 = st.columns(2)
with col1:
    submit = st.button("Submit")
with col2:
    clear = st.button("Clear")

if clear:
    st.experimental_rerun()  # Clears everything

if submit:
    if user_input.strip() != "":
        prediction, probs = predict(user_input)
        st.markdown(f"### Predicted Emotion: **{prediction.upper()}**")

        # Show percentages as a bar chart
        df = pd.DataFrame({
            'Emotion': list(class_labels.values()),
            'Probability': probs
        })
        df['Percentage'] = df['Probability'] * 100
        st.bar_chart(df.set_index('Emotion')['Percentage'])

        # Detailed percentages
        st.markdown("#### Detailed Probabilities:")
        for i, emotion in class_labels.items():
            st.markdown(f"{emotion.title()}: **{probs[i]*100:.2f}%**")
    else:
        st.warning("Please enter some text to predict.")