# 🧠 SentiScope: Explainable Sentiment Analysis Pipeline

SentiScope is an end-to-end Machine Learning pipeline that not only predicts the sentiment of text but visually explains its reasoning using Game Theory (SHAP). 

## 🚀 Features
- **Transformer-based NLP:** Utilizes Hugging Face `DistilBERT` for state-of-the-art accuracy.
- **Explainable AI (XAI):** Integrates SHAP to break the "black box" and highlight word-level contributions.
- **Interactive UI:** Built with Gradio for instant web-based inference.

## 🛠️ Tech Stack
- **Language:** Python 3.11
- **Deep Learning:** PyTorch, Hugging Face Transformers, Datasets
- **Explainability:** SHAP (SHapley Additive exPlanations)
- **Frontend:** Gradio

## ⚙️ Installation & Usage
1. Clone the repository: `git clone <your-repo-link>`
2. Create virtual env: `python -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run the web app: `python app.py`

## 🔮 Future Improvements
- Expand to multi-class classification (Neutral sentiment).
- Containerize the application using Docker for easier deployment.