# ============================================================================
# File: calculate_metrics.py
# Purpose: NLG metric utilities (one entry point for BLEU / NIST / METEOR / ROUGE-L / CIDEr)
# Input: list of reference texts, list of hypothesis texts
# Output: dict with the 5 metrics
# Upstream dependencies: NLTK, nltk_data/, pycocoevalcap (if CIDEr is enabled)
# Downstream users: code/evaluate.py
# Version: v2.0 (migrated from the earlier standalone metric script)
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
import os
import json
import numpy as np
from nltk.translate import bleu_score
from nltk.translate import nist_score
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from nltk.tokenize import word_tokenize
import nltk
from pycocoevalcap.cider.cider import Cider

# Set the NLTK data path
nltk_data_path = os.path.join(os.getcwd(), "NLTK", "nltk_data")
nltk.data.path = [
    nltk_data_path,
    os.path.join(nltk_data_path, "corpora", "wordnet", "wordnet"),  # Add the full wordnet path
    os.path.join(nltk_data_path, "corpora", "omw-1.4"),
    os.path.join(nltk_data_path, "tokenizers", "punkt")
]

# Check the required NLTK resources
required_resources = ['punkt', 'wordnet', 'omw-1.4']
for resource in required_resources:
    try:
        if resource == 'wordnet':
            # Handle the wordnet resource path specially
            nltk.data.find(os.path.join('corpora', 'wordnet', 'wordnet', 'index.noun'))
        else:
            nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else f'corpora/{resource}')
        print(f"Loaded NLTK resource: {resource}")
    except LookupError as e:
        print(f"Warning: resource not found {resource}")

def load_results(file_path):
    """Load the raw results file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_bleu(predictions, references):
    """Compute the BLEU score."""
    # Use simple whitespace tokenization instead of word_tokenize
    predictions = [pred.lower().split() for pred in predictions]
    references = [[ref.lower().split()] for ref in references]
    weights = (0.25, 0.25, 0.25, 0.25)  # BLEU-4
    return bleu_score.corpus_bleu(references, predictions, weights=weights)

def calculate_nist(predictions, references):
    """Compute the NIST score."""
    # Use simple whitespace tokenization instead of word_tokenize
    predictions = [pred.lower().split() for pred in predictions]
    references = [[ref.lower().split()] for ref in references]
    return nist_score.corpus_nist(references, predictions, n=4)

def calculate_meteor(predictions, references):
    """Compute the METEOR score."""
    scores = []
    total = len(predictions)
    for idx, (pred, ref) in enumerate(zip(predictions, references)):
        # Use simple whitespace tokenization instead of word_tokenize
        pred_tokens = pred.lower().split()
        ref_tokens = ref.lower().split()
        score = meteor_score([ref_tokens], pred_tokens)
        scores.append(score)
        if (idx + 1) % 100 == 0:
            print(f"METEOR progress: {idx + 1}/{total} ({(idx + 1)/total*100:.2f}%)")
    return np.mean(scores)

def calculate_rouge_l(predictions, references):
    """Compute the ROUGE-L score."""
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = []
    total = len(predictions)
    for idx, (pred, ref) in enumerate(zip(predictions, references)):
        score = scorer.score(ref, pred)['rougeL'].fmeasure
        scores.append(score)
        if (idx + 1) % 100 == 0:
            print(f"ROUGE-L progress: {idx + 1}/{total} ({(idx + 1)/total*100:.2f}%)")
    return np.mean(scores)

def calculate_cider(predictions, references):
    """Compute the CIDEr score."""
    scorer = Cider()
    # Convert the format for the CIDEr scorer
    refs = {i: [ref] for i, ref in enumerate(references)}
    preds = {i: [pred] for i, pred in enumerate(predictions)}
    score, scores = scorer.compute_score(refs, preds)
    return score

def main():
    # Load the raw results
    results_file = "results/evaluation_20250402_230852/samples.json"
    results_path = os.path.join(os.getcwd(), results_file)
    print(f"\nLoading results file: {results_path}")
    
    # Data loading and processing
    results = load_results(results_path)
    if isinstance(results, list):
        # If the results are a list, use them directly
        predictions = [item['generated'] for item in results]
        references = [item['reference'] for item in results]
    else:
        # If the results are a dict, use the original format
        predictions = results['predictions']
        references = results['references']
    
    print(f"Data loaded, total samples: {len(predictions)}")
    print("\n" + "="*50)
    
    # Compute the metrics
    metrics = {}
    
    print("\n1. Computing BLEU...")
    metrics['BLEU'] = calculate_bleu(predictions, references)
    print(f"BLEU done: {metrics['BLEU']:.4f}")
    
    print("\n2. Computing NIST...")
    metrics['NIST'] = calculate_nist(predictions, references)
    print(f"NIST done: {metrics['NIST']:.4f}")
    
    print("\n3. Computing METEOR...")
    metrics['METEOR'] = calculate_meteor(predictions, references)
    print(f"METEOR done: {metrics['METEOR']:.4f}")
    
    print("\n4. Computing ROUGE-L...")
    metrics['ROUGE-L'] = calculate_rouge_l(predictions, references)
    print(f"ROUGE-L done: {metrics['ROUGE-L']:.4f}")
    
    print("\n5. Computing CIDEr...")
    metrics['CIDEr'] = calculate_cider(predictions, references)
    print(f"CIDEr done: {metrics['CIDEr']:.4f}")
    
    # Save the results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(os.getcwd(), "results")
    output_file = os.path.join(output_dir, f"additional_metrics_{timestamp}.json")
    
    # Make sure the results directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    # Print the final results
    print("\n" + "="*50)
    print("Final evaluation results:")
    print("="*50)
    for metric, score in metrics.items():
        print(f"{metric}: {score:.4f}")
    
    print("\n" + "="*50)
    print(f"Results file saved to:")
    print(f"- absolute path: {output_file}")
    print(f"- relative path: results/additional_metrics_{timestamp}.json")

if __name__ == "__main__":
    from datetime import datetime
    main()