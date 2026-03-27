from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud

with open('corpus.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

docs = len(lines)
tokens = []
for line in lines:
    tokens.extend(line.strip().split())

total_tokens = len(tokens)
vocab = set(tokens)
vocab_size = len(vocab)

print(f"Dataset Statistics:")
print(f"Total documents: {docs}")
print(f"Total tokens: {total_tokens}")
print(f"Vocabulary size: {vocab_size}")

# Word Cloud
word_freq = Counter(tokens)
wc = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(word_freq)

plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud of IIT Jodhpur Corpus')
plt.savefig('wordcloud.png')
print("Word cloud saved as wordcloud.png")
