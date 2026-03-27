import os
from gensim.models import Word2Vec

# We will pick the two best standard models:
# CBOW (d=100, w=5, ns=10)
# Skipgram (d=100, w=5, ns=10)
cbow_file = 'cbow_d100_w5_ns10.model'
sg_file = 'skipgram_d100_w5_ns10.model'

models = {}
if os.path.exists(cbow_file):
    models['CBOW'] = Word2Vec.load(cbow_file)
if os.path.exists(sg_file):
    models['Skip-gram'] = Word2Vec.load(sg_file)

if not models:
    print("Models not found!")
    exit(1)

words_to_check = ['research', 'student', 'phd', 'exam']

with open("analysis_results.txt", "w", encoding="utf-8") as f:
    for model_name, model in models.items():
        f.write(f"=== {model_name} Model ===\n\n")
        f.write("Task 3.1: Nearest Neighbors\n")
        for word in words_to_check:
            try:
                sims = model.wv.most_similar(word, topn=5)
                f.write(f"  Nearest to '{word}':\n")
                for w, score in sims:
                    f.write(f"    - {w}: {score:.4f}\n")
            except KeyError:
                f.write(f"  Word '{word}' not in vocabulary.\n")
        
        f.write("\nTask 3.2: Analogy Experiments\n")
        analogies = [
            ("ug", "btech", "pg"),
            ("student", "study", "researcher"),
            ("btech", "four", "mtech")
        ]
        # Let's try some typical analogies that might exist
        for w1, w2, w3 in analogies:
            f.write(f"  Analogy: {w1} relates to {w2} as {w3} relates to ?\n")
            try:
                sims = model.wv.most_similar(positive=[w2, w3], negative=[w1], topn=3)
                f.write(f"    -> Top answers: {', '.join([f'{w} ({s:.4f})' for w, s in sims])}\n")
            except KeyError as e:
                f.write(f"    -> Cannot test analogy (missing word {e}).\n")
        f.write("\n")

print("Analysis results saved to analysis_results.txt.")
