import os

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Local folder if it exists (after running the notebook), otherwise the model on the Hugging Face Hub
MODEL_DIR = "emotion_distilbert" if os.path.isdir("emotion_distilbert") else "jadezrx/emotion-distilbert-tweets"

st.set_page_config(page_title="Emotion Detection", page_icon="🙂")


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


tokenizer, model = load_model()
labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

st.title("Emotion Detection in Tweets")
st.write("Type a tweet. The model gives the probability of six emotions: "
         "sadness, joy, love, anger, fear and surprise.")
st.caption("The model was trained on English tweets. It always chooses one emotion, even for neutral text.")

examples = {
    "Choose an example": "",
    "Support, angry": "My order is late AGAIN. This is the third time. Unacceptable!",
    "Support, happy": "Thank you so much for the quick refund, I really appreciate your help.",
    "Fear": "I am worried that my package will never arrive.",
    "Irony (hard case)": "Great, another delay. I just love waiting two hours for my train.",
}
choice = st.selectbox("Examples", list(examples.keys()))
text = st.text_area("Your tweet", value=examples[choice], height=100)

if st.button("Analyse") and text.strip():
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0].numpy()
    df = pd.DataFrame({"emotion": labels, "probability": probs}).sort_values("probability", ascending=False)
    top = df.iloc[0]
    st.subheader(f"Main emotion: {top['emotion']} ({top['probability']:.0%})")
    if top["probability"] < 0.6:
        st.warning("The model is not sure. The text may be neutral, ironic or have mixed emotions.")
    st.bar_chart(df.set_index("emotion"))
