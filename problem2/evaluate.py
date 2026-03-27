"""
evaluate.py – Compute Novelty Rate and Diversity for generated names.

Usage:
  python evaluate.py

Reads:
  TrainingNames.txt
  generated/rnn_names.txt
  generated/blstm_names.txt
  generated/attention_names.txt

Metrics:
  Novelty Rate  = % of generated names NOT in the training set
  Diversity     = unique generated names / total generated names
"""

import os

TRAINING_FILE = 'TrainingNames.txt'
GEN_DIR       = 'generated'
MODELS        = ['rnn', 'blstm', 'attention']


def load_set(filepath):
    """Load names into a lower-cased set for case-insensitive comparison."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return set(line.strip().lower() for line in f if line.strip())


def load_list(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def compute_metrics(generated_list, training_set):
    total      = len(generated_list)
    if total == 0:
        return 0.0, 0.0

    unique     = set(n.lower() for n in generated_list)
    novel      = unique - training_set

    novelty    = len(novel) / total * 100          # %
    diversity  = len(unique) / total * 100         # %
    return novelty, diversity


def evaluate():
    if not os.path.exists(TRAINING_FILE):
        raise FileNotFoundError(f"'{TRAINING_FILE}' not found.")

    training_set = load_set(TRAINING_FILE)
    print(f"\nTraining names loaded : {len(training_set)}\n")

    header = f"{'Model':<12}  {'Total':>6}  {'Unique':>6}  {'Novelty%':>10}  {'Diversity%':>11}"
    print(header)
    print('-' * len(header))

    results = {}
    for model in MODELS:
        path = os.path.join(GEN_DIR, f'{model}_names.txt')
        if not os.path.exists(path):
            print(f"  {model:<10}  [file not found: {path}]")
            continue

        gen_list        = load_list(path)
        novelty, diversity = compute_metrics(gen_list, training_set)
        unique_count    = len(set(n.lower() for n in gen_list))
        results[model]  = {
            'total':     len(gen_list),
            'unique':    unique_count,
            'novelty':   novelty,
            'diversity': diversity,
        }
        print(f"  {model.upper():<10}  {len(gen_list):>6}  {unique_count:>6}  "
              f"{novelty:>9.1f}%  {diversity:>10.1f}%")

    print()

    # Qualitative samples
    for model in MODELS:
        path = os.path.join(GEN_DIR, f'{model}_names.txt')
        if not os.path.exists(path):
            continue
        gen_list = load_list(path)
        print(f"[{model.upper()}] Representative samples (first 20):")
        for nm in gen_list[:20]:
            print(f"    {nm}")
        print()

    return results


if __name__ == '__main__':
    evaluate()
