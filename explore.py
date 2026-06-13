# explore.py
from datasets import load_dataset
from transformers import AutoTokenizer

def explore_data_and_tokens():
    print("Loading SST-2 Dataset...")
    dataset = load_dataset("glue", "sst2")
    
    print("\n--- Dataset Structure ---")
    print(dataset)
    
    print("\n--- Example Data ---")
    sample = dataset['train'][0]
    print(f"Text: {sample['sentence']}")
    print(f"Label: {sample['label']} (1=Positive, 0=Negative)")
    
    print("\nLoading DistilBERT Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    print("\n--- Tokenization Example ---")
    text = sample['sentence']
    tokens = tokenizer(text, padding="max_length", truncation=True, max_length=16)
    
    print(f"Original: {text}")
    print(f"Tokens: {tokenizer.convert_ids_to_tokens(tokens['input_ids'])}")
    print(f"Input IDs: {tokens['input_ids']}")
    print(f"Attention Mask: {tokens['attention_mask']}")

if __name__ == "__main__":
    explore_data_and_tokens()