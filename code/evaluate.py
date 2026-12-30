# ============================================================================
# File: evaluate.py
# Purpose: evaluation script (BLEU / NIST / METEOR / ROUGE-L / CIDEr on NLG tasks)
# Input: path of the trained checkpoint, path of the test set
# Output: JSON file with the metrics + terminal output
# Upstream dependencies: code/calculate_metrics.py, code/fourier_ft/
# Downstream users: the completion hook of experiments/run.py (writes master_table.csv)
# Version: v2.0 (migrated from the earlier standalone evaluation script)
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
import os
import torch
import numpy as np
import json  # Add the json import
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import FourierFTConfig, FourierFTModel  # Add the PEFT imports
from datasets import load_dataset, load_from_disk  # Add the load_from_disk import
from rouge_score import rouge_scorer
from datetime import datetime  # Add the datetime import

# Set up paths
MODEL_PATH = os.path.join(os.getcwd(), "output", "final_model_0314-v1")  # Set to the actual model path

# Check GPU availability and set the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Set GPU memory options
# Adjust the GPU memory options
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    # Finer-grained GPU memory settings
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i} total memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f}GB")
        torch.cuda.set_per_process_memory_fraction(0.85, i)  # Lower the memory fraction

# Adjust model loading
print("Loading the model...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",  # Use auto instead of balanced
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        # Remove the load_in_8bit=True option
    )
    print("Base model loaded")
    
    # Adjust the multi-GPU settings
    if torch.cuda.device_count() > 1:
        print(f"Configuring {torch.cuda.device_count()} GPUs...")
        # Use DataParallel rather than DistributedDataParallel, since the latter needs extra environment setup
        model = torch.nn.DataParallel(model)
        print("Multi-GPU configuration done")
    else:
        print("Using a single GPU")
        
    print("Loading the tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("Tokenizer loaded")
    
except Exception as e:
    print(f"Failed to load the model: {str(e)}")
    raise e

# Set the model to evaluation mode
model.eval()
print("Model set to evaluation mode")

# Add the new imports
from nltk.translate import bleu_score, nist_score
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider
import nltk
from nltk.tokenize import word_tokenize

# Download the required NLTK resources
def download_nltk_resources():
    resources = ['punkt', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logging.warning(f"Failed to download NLTK resource {resource}: {str(e)}")

# Call the download function at the start of the code
download_nltk_resources()

def generate_text(prompt, max_length=100):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        # Use model.module to access the original model wrapped by DataParallel
        if isinstance(model, torch.nn.DataParallel):
            output_sequences = model.module.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                min_length=20,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                num_return_sequences=1,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        else:
            output_sequences = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                min_length=20,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                num_return_sequences=1,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
    
    generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
    return generated_text

# Initialize the ROUGE scorer
print("Initializing the evaluation metrics...")
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# Load the dataset
print("Loading the test dataset...")
try:
    dataset_path = os.path.join(os.getcwd(), "datasets", "e2e_nlg_dataset")
    print(f"Loading the dataset from a local path: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    test_dataset = dataset["test"]
    print(f"Loaded {len(test_dataset)} test samples")
except Exception as e:
    print(f"Failed to load the dataset: {str(e)}")
    print(f"Error details: {str(e.__class__.__name__)}")
    exit(1)

# Create the results directory and the log file
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = os.path.join(os.getcwd(), "results", f"evaluation_{timestamp}")
os.makedirs(results_dir, exist_ok=True)

# Set up the log file
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(results_dir, 'evaluation.log')),
        logging.StreamHandler()
    ]
)

def save_results(results, save_dir, filename):
    """Save the evaluation results to a file."""
    file_path = os.path.join(save_dir, f"{filename}.json")
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logging.info(f"Results saved to: {file_path}")

# Check for a checkpoint file
checkpoint_file = os.path.join(results_dir, "checkpoint.json")
if os.path.exists(checkpoint_file):
    with open(checkpoint_file, 'r', encoding='utf-8') as f:
        checkpoint = json.load(f)
    predictions = checkpoint['predictions']
    references = checkpoint['references']
    start_idx = len(predictions)
    logging.info(f"Resumed from checkpoint, {start_idx} samples already processed")
else:
    predictions = []
    references = []
    start_idx = 0

# Adjust the evaluation loop to process data in batches
batch_size = 4
checkpoint_frequency = 100  # Save every 100 processed samples

def calculate_metrics(predictions, references, scorer):
    """Compute several evaluation metrics."""
    metrics = {}
    total = len(predictions)
    
    # 1. Compute the BLEU score
    logging.info("Computing the BLEU score...")
    pred_tokens = [word_tokenize(pred.lower()) for pred in predictions]
    ref_tokens = [[word_tokenize(ref.lower())] for ref in references]
    metrics['BLEU'] = bleu_score.corpus_bleu(ref_tokens, pred_tokens, 
                                            weights=(0.25, 0.25, 0.25, 0.25))
    
    # 2. Compute the NIST score
    logging.info("Computing the NIST score...")
    metrics['NIST'] = nist_score.corpus_nist(ref_tokens, pred_tokens, n=4)
    
    # 3. Compute the METEOR score
    logging.info("Computing the METEOR score...")
    meteor_scores = []
    for idx, (pred, ref) in enumerate(zip(pred_tokens, ref_tokens)):
        score = meteor_score([ref[0]], pred)
        meteor_scores.append(score)
        if (idx + 1) % 50 == 0:
            logging.info(f"METEOR progress: {idx + 1}/{total} ({(idx + 1)/total*100:.2f}%)")
    metrics['METEOR'] = np.mean(meteor_scores)
    
    # 4. Compute the ROUGE-L score
    logging.info("Computing the ROUGE-L score...")
    rouge_scores = []
    for idx, (pred, ref) in enumerate(zip(predictions, references)):
        score = scorer.score(ref, pred)['rougeL'].fmeasure
        rouge_scores.append(score)
        if (idx + 1) % 50 == 0:
            logging.info(f"ROUGE-L progress: {idx + 1}/{total} ({(idx + 1)/total*100:.2f}%)")
    metrics['ROUGE-L'] = np.mean(rouge_scores)
    
    # 5. Compute the CIDEr score
    logging.info("Computing the CIDEr score...")
    cider_scorer = Cider()
    refs = {i: [ref] for i, ref in enumerate(references)}
    preds = {i: [pred] for i, pred in enumerate(predictions)}
    metrics['CIDEr'], _ = cider_scorer.compute_score(refs, preds)
    
    return metrics

try:
    for i in range(start_idx, len(test_dataset), batch_size):
        batch = test_dataset[i:i + batch_size]
        input_texts = batch["meaning_representation"]
        reference_texts = batch["human_reference"]
        
        # Generate text in batches
        generated_texts = []
        for input_text in input_texts:
            generated_text = generate_text(input_text)
            generated_texts.append(generated_text)
        
        predictions.extend(generated_texts)
        references.extend(reference_texts)
        
        logging.info(f"Processed {min(i + batch_size, len(test_dataset))}/{len(test_dataset)} samples")
        
        # Periodically save the checkpoint and compute intermediate results
        if (i + batch_size) % checkpoint_frequency == 0:
            checkpoint = {
                'predictions': predictions,
                'references': references
            }
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)
            
            # Compute and save the current intermediate results
            current_metrics = calculate_metrics(predictions, references, scorer)
            save_results(current_metrics, results_dir, f"intermediate_results_{i+batch_size}")
            
            # Print the current results
            logging.info("\nCurrent evaluation results:")
            for metric, score in current_metrics.items():
                logging.info(f"{metric}: {score:.4f}")
            
            logging.info(f"Saved checkpoint and intermediate results up to sample {i+batch_size}")

except Exception as e:
    error_msg = f"Error during processing: {str(e)}"
    logging.error(error_msg)
    if predictions:
        checkpoint = {
            'predictions': predictions,
            'references': references
        }
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        logging.info("Checkpoint saved")
    raise e

# Compute and save the final results
final_metrics = calculate_metrics(predictions, references, scorer)
save_results(final_metrics, results_dir, "final_results")
logging.info("Evaluation finished; final results saved")

# Compute the ROUGE score
print("\nEvaluation results:")
rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
for pred, ref in zip(predictions, references):
    scores = scorer.score(ref, pred)
    for metric in rouge_scores:
        rouge_scores[metric].append(scores[metric].fmeasure)

# Compute the average score
results = {metric: np.mean(scores) for metric, scores in rouge_scores.items()}
for metric, score in results.items():
    print(f"{metric}: {score:.4f}")

# Save the results
results_dir = os.path.join(os.getcwd(), "results")
os.makedirs(results_dir, exist_ok=True)

# Name the result file with a timestamp
from datetime import datetime
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_file = os.path.join(results_dir, f"evaluation_results_{timestamp}.txt")
with open(results_file, "w", encoding="utf-8") as f:
    f.write("Evaluation results\n")
    f.write("=" * 50 + "\n\n")
    
    f.write("Metrics:\n")
    for metric, score in final_metrics.items():
        f.write(f"{metric}: {score:.4f}\n")
    
    f.write("\nGenerated examples:\n")
    for i, (input_text, gen_text, ref_text) in enumerate(zip(test_dataset["meaning_representation"][:5], predictions[:5], references[:5])):
        f.write(f"\nExample {i+1}:\n")
        f.write(f"Input: {input_text}\n")
        f.write(f"Generated: {gen_text}\n")
        f.write(f"Reference: {ref_text}\n")
        f.write("-" * 50 + "\n")

# Save the raw data
raw_results = {
    'predictions': predictions,
    'references': references,
    'metrics': final_metrics
}

raw_results_file = os.path.join(results_dir, f"raw_results_{timestamp}.json")
with open(raw_results_file, "w", encoding="utf-8") as f:
    json.dump(raw_results, f, ensure_ascii=False, indent=2)

print(f"\nResults saved to: {results_file}")
print(f"Raw data saved to: {raw_results_file}")