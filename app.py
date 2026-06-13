# app.py
import gradio as gr
import torch
import shap
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. Load Models globally
MODEL_PATH = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# 2. Wrapper for SHAP
def f(x):
    tv = torch.tensor([tokenizer.encode(v, padding='max_length', max_length=128, truncation=True) for v in x])
    attention_mask = (tv != 0).type(torch.int64)
    with torch.no_grad():
        outputs = model(tv, attention_mask=attention_mask)[0].detach().cpu().numpy()
    scores = (np.exp(outputs) / np.exp(outputs).sum(-1, keepdims=True))
    return scores

# 3. Main prediction and explanation function
def analyze_text(text):
    if not text.strip():
        return "Please enter text.", 0.0, "<p>No data</p>"
        
    # Get Prediction
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class_id = logits.argmax().item()
    confidence = torch.softmax(logits, dim=-1)[0][predicted_class_id].item()
    label = "Positive 🟢" if predicted_class_id == 1 else "Negative 🔴"
    
    # Get SHAP Explanation
    explainer = shap.Explainer(f, tokenizer)
    shap_values = explainer([text])
    
    # Generate HTML visualization
    html_out = shap.plots.text(shap_values, display=False)
    
    return label, round(confidence * 100, 2), html_out

# 4. Gradio UI Layout
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 SentiScope: Explainable AI Pipeline")
    gr.Markdown("Enter a review or sentence below. SentiScope uses **DistilBERT** to predict sentiment, and **SHAP** to visually explain exactly *which words* influenced the model's decision.")
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(lines=5, label="Input Text", placeholder="Type a movie or product review here...")
            analyze_btn = gr.Button("Analyze Sentiment", variant="primary")
            
        with gr.Column():
            output_label = gr.Textbox(label="Prediction")
            output_conf = gr.Number(label="Confidence (%)")
            
    gr.Markdown("### 🔍 AI Decision Breakdown (SHAP)")
    gr.Markdown("*Red words push the prediction towards Positive. Blue words push towards Negative.*")
    output_html = gr.HTML(label="SHAP Explanation")
    
    analyze_btn.click(fn=analyze_text, inputs=input_text, outputs=[output_label, output_conf, output_html])

if __name__ == "__main__":
    demo.launch(share=True)