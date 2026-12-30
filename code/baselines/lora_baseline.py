# ============================================================================
# File: baselines/lora_baseline.py
# Purpose: LoRA baseline training script (the LoRA column of the baseline table)
# Input: command-line arguments (rank, target_modules, dataset, etc.)
# Output: checkpoint of the LoRA-fine-tuned model + training log
# Upstream dependencies: peft (LoraConfig), transformers
# Downstream users: code/evaluate.py and the spectral analysis scripts (export of ΔW)
# Version: v2.0 (migrated from the earlier standalone LoRA script)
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
    TrainerCallback,
)
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, TaskType

# Set up paths
MODEL_PATH = os.path.join(os.getcwd(), "pretrained_models", "gpt2-medium", "snapshots", "latest")
OUTPUT_DIR = os.path.join(os.getcwd(), "output_lora")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# GPU settings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load model and tokenizer
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    use_cache=False
)
model = model.to(device)

# Make sure the tokenizer has the correct special tokens
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    model.resize_token_embeddings(len(tokenizer))

# LoRA configuration
print("Applying LoRA configuration...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj"],
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM,
    modules_to_save=None  # Set explicitly to None
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Load the dataset
try:
    dataset_path = os.path.join(os.getcwd(), "datasets", "e2e_nlg_dataset")
    print(f"Loading dataset from a local path: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    print("Training set size:", len(dataset["train"]))
except Exception as e:
    print(f"Failed to load the dataset: {str(e)}")
    exit(1)

def preprocess_function(examples):
    texts = examples.get("human_reference", [])
    if isinstance(texts, str):
        texts = [texts]
    
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors=None
    )
    
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": encoded["input_ids"].copy()
    }

# Preprocess the dataset
print("Preprocessing dataset...")
train_dataset = dataset["train"].map(
    preprocess_function,
    batched=True,
    batch_size=100,
    remove_columns=dataset["train"].column_names,
    desc="Processing training set"
)

eval_dataset = train_dataset.select(range(min(1000, len(train_dataset))))

# Adjust the training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=4,
    evaluation_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    logging_steps=10,
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_ratio=0.1,
    gradient_accumulation_steps=8,
    load_best_model_at_end=True,
    fp16=False,
    report_to="none"  # Disable all reporting tools, including wandb
)

class TrainingCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % args.logging_steps == 0:
            if state.log_history:
                loss = state.log_history[-1].get("loss", None)
                print(f"\nProgress: Epoch {state.epoch:.2f} | "
                      f"Step {state.global_step}/{state.max_steps} | "
                      f"Loss: {loss:.4f}" if loss else "N/A")

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    callbacks=[TrainingCallback()]
)

# Start training
print("Starting training...")
trainer.train()

# Save the model
print("Saving the model...")
final_model_path = os.path.join(OUTPUT_DIR, "final_lora_model-0401")
trainer.model.save_pretrained(final_model_path)
tokenizer.save_pretrained(final_model_path)
print(f"Model saved to {final_model_path}")