# train.py
import torch
import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer
)

def compute_metrics(eval_pred):
    """Calculates accuracy, precision, recall, and f1 during evaluation."""
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    accuracy = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = metric_f1.compute(predictions=predictions, references=labels)["f1"]
    
    return {"accuracy": accuracy, "f1": f1}

def main():
    # 1. Load Dataset and Tokenizer
    dataset = load_dataset("glue", "sst2")
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 2. Tokenize the dataset
    def tokenize_function(examples):
        return tokenizer(examples["sentence"], padding="max_length", truncation=True, max_length=128)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # 3. Load Model with binary classification head
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 4. Define Training Arguments
    training_args = TrainingArguments(
        output_dir="./model_output",
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,      # 3 epochs is standard for fine-tuning
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True,
    )

    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        compute_metrics=compute_metrics,
    )

    # 6. Train and Save
    print("Starting training...")
    trainer.train()
    
    print("Evaluating...")
    eval_results = trainer.evaluate()
    print(f"Evaluation Results: {eval_results}")
    
    print("Saving model to ./model_output/final_model")
    model.save_pretrained("./model_output/final_model")
    tokenizer.save_pretrained("./model_output/final_model")

if __name__ == "__main__":
    main()