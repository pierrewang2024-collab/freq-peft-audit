# ============================================================================
# File: train.py
# Purpose: main HeuFouFT training script (frequency-domain fine-tuning of GPT-2 / Llama with the FourierFT package)
# Input: command-line arguments (model name, dataset name, target layers, n_frequency, scaling, etc.)
# Output: checkpoint of the trained model, training log (loss / lr curves)
# Upstream dependencies: code/fourier_ft/ (FourierFT layer), code/data_loaders.py
# Downstream users: code/evaluate.py, experiments/run.py
# Version: v2.0 (migrated from the earlier standalone training script)
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_from_disk
from peft import FourierFTConfig, FourierFTModel, get_peft_model
from datasets import load_dataset
# Add at the very top of the file (before all imports)
import multiprocessing

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

# Set up paths
MODEL_PATH = os.path.join(os.getcwd(), "pretrained_models", "gpt2-medium", "snapshots", "latest")
DATASET_PATH = "e2e_nlg"
OUTPUT_DIR = os.path.join(os.getcwd(), "output")

# Make sure the output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check GPU availability and set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Add memory optimization before training
torch.cuda.empty_cache()
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# Load model and tokenizer (only once)
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH).to(device)  # Move directly to the device

# If the tokenizer has no pad_token, set it to eos_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Adjust the dataset loading and processing
try:
    dataset_path = os.path.join(os.getcwd(), "datasets", "e2e_nlg_dataset")
    print(f"Loading the dataset from a local path: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    
    # Print information about the raw dataset
    original_train = dataset["train"].flatten_indices()
    print("Raw training set size:", len(original_train))
    print("Training set columns:", original_train.column_names)
    
    # Make sure the dataset is not empty
    if len(original_train) == 0:
        raise ValueError("The raw dataset is empty!")
    
    # Take only the first 100 samples for testing, to make sure the index range is valid
    num_samples = min(100, len(original_train))
    small_dataset = original_train.select(range(num_samples))
    print("Test training set size:", len(small_dataset))

    # Preprocess the data
    def preprocess_function(examples):
        # Restructure the processing logic so that valid samples are kept
        texts = examples["human_reference"]
        if not isinstance(texts, list):  # Handle single-sample and batch cases uniformly
            texts = [texts]
        
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        valid_count = 0
        for text in texts:
            if not isinstance(text, str) or not text.strip():  # Strict type checking
                print(f"Invalid text sample found: {text}")
                continue
                
            encoded = tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors=None
            )
            # Validate the encoding result
            if len(encoded["input_ids"]) != 128:
                print(f"Sample with abnormal length: {text}")
                continue
                
            batch["input_ids"].append(encoded["input_ids"])
            batch["attention_mask"].append(encoded["attention_mask"])
            batch["labels"].append(encoded["input_ids"])
            valid_count += 1
        
        print(f"Valid samples in this batch: {valid_count}/{len(texts)}")
        return batch if valid_count > 0 else None
    
    # Preprocess the dataset (multiprocessing fully disabled)
    print("Preprocessing the dataset...")
    train_dataset = small_dataset.map(
        preprocess_function,
        batched=True,
        batch_size=10,
        remove_columns=small_dataset.column_names,
        desc="Processing the training set",
        num_proc=None  # Disable multiprocessing
    )
    
    # Adjust the filtering logic (remove all multiprocessing)
    train_dataset = train_dataset.filter(
        lambda example: example["input_ids"] is not None
    )
    
    # Make sure the dataset is contiguous
    train_dataset = train_dataset.flatten_indices()
    
    # Create a new Dataset object
    from datasets import Dataset
    processed_data = {
        "input_ids": [],
        "attention_mask": [],
        "labels": []
    }
    
    # Collect all valid samples
    for idx, item in enumerate(train_dataset):
        if item["input_ids"] is not None and len(item["input_ids"]) == 128:
            processed_data["input_ids"].append(item["input_ids"])
            processed_data["attention_mask"].append(item["attention_mask"])
            processed_data["labels"].append(item["labels"])
    
    # Create a new Dataset object
    train_dataset = Dataset.from_dict(processed_data)
    
    # Convert to torch format
    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )
    
    # Validate the dataset
    print("Final dataset size:", len(train_dataset))
    if len(train_dataset) > 0:
        print("Example - input_ids:", train_dataset[0]["input_ids"][:5])
        print("Example - labels:", train_dataset[0]["labels"][:5])
    else:
        raise ValueError("The preprocessed dataset is empty!")
    
    # Make sure the dataset can be indexed correctly
    train_dataset = train_dataset.with_format("torch")[:]  # Load all data explicitly

except Exception as e:
    print(f"Dataset processing failed: {str(e)}")
    exit(1)

# Data collator (created only once)
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# Configure FourierFT
peft_config = FourierFTConfig(
    target_modules=["c_attn", "c_proj"],
    init_weights=True,
    scaling=150.0,
    n_frequency=1000,
    inference_mode=False,
    fan_in_fan_out=True,
    modules_to_save=None
)

# Apply FourierFT to the model
model = FourierFTModel(
    model, 
    peft_config,
    adapter_name="default"
)

# Move the model to the GPU and set up gradients
model = model.to(device)
model.enable_input_require_grads()  # Enable input gradients
for param in model.parameters():
    param.requires_grad_(True)  # Use the requires_grad_ method

# Validate the model parameters
trainable_params = 0
all_param = 0
for name, param in model.named_parameters():
    all_param += param.numel()
    if param.requires_grad:
        trainable_params += param.numel()
print(
    f"trainable params: {trainable_params} || "
    f"all params: {all_param} || "
    f"trainable%: {100 * trainable_params / all_param}"
)

# Set the training arguments (only once)
# Set the training arguments (fix duplicate arguments)
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    evaluation_strategy="no",
    save_strategy="epoch",
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=100,
    fp16=True,
    gradient_accumulation_steps=8,
    warmup_steps=500,
    weight_decay=0.01,
    gradient_checkpointing=True,
    max_grad_norm=0.3,
    report_to="none",
    dataloader_num_workers=0,  # Single-process data loading
    dataloader_pin_memory=False  # Disable memory pinning (remove the duplicate argument)
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=None,
    data_collator=data_collator,
)

# Start training
print("Starting training...")
trainer.train()

# Adjust how the model is saved
print("Saving the model...")
peft_model_id = os.path.join(OUTPUT_DIR, "final_model_0314-v1")
model.save_pretrained(peft_model_id, safe_serialization=False)
tokenizer.save_pretrained(peft_model_id)
print(f"Model saved to {peft_model_id}")