# explain.py
import torch
import shap
import scipy as sp
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the model we trained (or a pre-trained one if you skipped training)
MODEL_PATH = "distilbert-base-uncased-finetuned-sst-2-english" # Using a public fine-tuned one for instant testing
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

def predict_sentiment(texts):
    """Function required by SHAP to get raw probabilities."""
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    # Convert logits to probabilities using Softmax
    scores = (np.exp(outputs.logits.numpy()) / np.sum(np.exp(outputs.logits.numpy()), axis=1, keepdims=True))
    return scores

def run_shap_explanation(text):
    import numpy as np
    # Initialize the SHAP Explainer
    explainer = shap.Explainer(predict_sentiment, tokenizer)
    
    # Generate SHAP values
    shap_values = explainer([text])
    
    # Get standard prediction
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class_id = logits.argmax().item()
    confidence = torch.softmax(logits, dim=-1)[0][predicted_class_id].item()
    label = "Positive" if predicted_class_id == 1 else "Negative"
    
    print(f"Prediction: {label} (Confidence: {confidence:.2f})")
    
    # Generate HTML plot
    html_plot = shap.plots.text(shap_values, display=False)
    return label, confidence, html_plot

if __name__ == "__main__":
    test_text = "The user interface is brilliant but the backend is incredibly slow."
    run_shap_explanation(test_text)
    print("SHAP explanation generated successfully.")