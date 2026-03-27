import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from gensim.models import Word2Vec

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

def plot_embeddings(model, title, file_name):
    # Get top 200 most frequent words + our target words
    target_words = ['research', 'student', 'phd', 'exam', 'btech', 'ug', 'pg']
    words = target_words.copy()
    
    # Add frequent words until we reach 150 total
    for w in model.wv.index_to_key:
        if w not in words and w.isalpha() and len(w) > 3:
            words.append(w)
        if len(words) >= 150:
            break

    # Filter out missing ones
    words = [w for w in words if w in model.wv]
    
    import numpy as np
    vectors = np.array([model.wv[w] for w in words])
    perp = min(15, vectors.shape[0] - 1) if vectors.shape[0] > 1 else 1
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
    points = tsne.fit_transform(vectors)
    
    plt.figure(figsize=(12, 10))
    plt.scatter(points[:, 0], points[:, 1], c='lightgray', marker='o')
    for i, word in enumerate(words):
        if word in target_words:
            plt.annotate(word, (points[i, 0], points[i, 1]), c='red', fontsize=12, weight='bold')
        else:
            plt.annotate(word, (points[i, 0], points[i, 1]), c='blue', fontsize=8, alpha=0.7)
            
    plt.title(f'{title} - t-SNE Visualization')
    plt.grid(True)
    plt.savefig(file_name)
    print(f"Saved {file_name}")

for m_name, mdl in models.items():
    plot_embeddings(mdl, m_name, f"tsne_{m_name.lower().replace('-', '')}.png")
