import torch
from transformers import (GPT2LMHeadModel,GPT2Tokenizer,GPT2Config,Trainer,TrainingArguments,DataCollatorForLanguageModeling)
from datasets import load_dataset
import os

#config
MODEL_NAME="gpt2"  # Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl
OUTPUT_DIR="./my_gpt2_model"
DATASET_PATH="wikitext"
DATASET_CONFIG="wikitext-2-raw-v1"

def prepare_dataset(tokenizer, dataset_name="wikitext", config="wikitext-2-raw-v1"):
    print(f"Loading dataset: {dataset_name}...")
    #For custom data: dataset = load_dataset('text', data_files={'train': 'my_data.txt'})
    dataset=load_dataset(dataset_name, config)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"],truncation=True,max_length=512,padding="max_length")
    
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(tokenize_function,batched=True,remove_columns=dataset["train"].column_names)
    return tokenized_dataset

def train_model():
    
    print(f"Loading {MODEL_NAME} model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenized_dataset = prepare_dataset(tokenizer, DATASET_PATH, DATASET_CONFIG)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=False)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,  # Adjust based on your needs
        per_device_train_batch_size=4,  # Reduce if you run out of memory
        save_steps=500,
        save_total_limit=2,
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_steps=100,
        logging_dir='./logs',
        report_to="none",  # Disable wandb/tensorboard
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset["train"],
    )
    
    # Train the model
    print("Starting training...")
    trainer.train()

    print(f"Saving model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("Training complete!")
    print(f"Model saved to: {OUTPUT_DIR}")
    print(f"Model size: ~500MB for GPT-2 Small")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cpu":
        print("WARNING: Training on CPU will be slow. GPU recommended!")
    
    train_model()

"""
NOTES:
- For custom text data, replace load_dataset with:
  dataset = load_dataset('text', data_files={'train': 'your_data.txt'})
  
- Model sizes:
  * gpt2 (Small): 117M params, ~500MB
  * gpt2-medium: 345M params, ~1.5GB
  * gpt2-large: 762M params, ~3GB
  * gpt2-xl: 1.5B params, ~6GB

- Training time (approximate on mid-range GPU):
  * Small dataset (WikiText-2): 1-2 hours
  * Large dataset: Several hours to days

- To use your own data:
  1. Create a text file with your training data
  2. Change DATASET_PATH to 'text'
  3. Add: data_files={'train': 'my_data.txt'} to load_dataset
"""