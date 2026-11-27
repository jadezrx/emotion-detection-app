# Emotion Detection in Tweets

NLP course project, EPF Engineering School.

Streamlit app for a DistilBERT model fine-tuned on the `dair-ai/emotion` dataset. It classifies English tweets
into six emotions: sadness, joy, love, anger, fear and surprise.

The model is downloaded from the Hugging Face Hub: [jadezrx/emotion-distilbert-tweets](https://huggingface.co/jadezrx/emotion-distilbert-tweets).

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
