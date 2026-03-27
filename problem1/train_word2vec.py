import os
from gensim.models import Word2Vec
import time

corpus_file = 'corpus.txt'
if not os.path.exists(corpus_file):
    print("Corpus file not found.")
    exit(1)

# Read corpus
sentences = []
with open(corpus_file, 'r', encoding='utf-8') as f:
    for line in f:
        sentences.append(line.strip().split())

print(f"Loaded {len(sentences)} sequences.")

# Experiments
dimensions = [50, 100]
window_sizes = [3, 5]
negative_samples = [5, 10]

models = {}

print("\n--- Training CBOW Models (sg=0) ---")
for dim in dimensions:
    for win in window_sizes:
        for ns in negative_samples:
            model_name = f"cbow_d{dim}_w{win}_ns{ns}"
            print(f"Training {model_name}...")
            start_time = time.time()
            model = Word2Vec(sentences, vector_size=dim, window=win, sg=0, negative=ns, min_count=1, workers=4)
            duration = time.time() - start_time
            print(f"  Finished in {duration:.2f}s. Vocab size: {len(model.wv)}")
            # Save the model
            model.save(f"{model_name}.model")
            models[model_name] = model

print("\n--- Training Skip-Gram Models (sg=1) ---")
for dim in dimensions:
    for win in window_sizes:
        for ns in negative_samples:
            model_name = f"skipgram_d{dim}_w{win}_ns{ns}"
            print(f"Training {model_name}...")
            start_time = time.time()
            model = Word2Vec(sentences, vector_size=dim, window=win, sg=1, negative=ns, min_count=1, workers=4)
            duration = time.time() - start_time
            print(f"  Finished in {duration:.2f}s. Vocab size: {len(model.wv)}")
            # Save the model
            model.save(f"{model_name}.model")
            models[model_name] = model

print("Training complete.")
