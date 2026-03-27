"""
data_utils.py – Character-level vocabulary and dataset utilities.
"""
import os
import torch
from torch.utils.data import Dataset

# Special tokens
PAD_TOKEN = '<PAD>'
SOS_TOKEN = '<SOS>'
EOS_TOKEN = '<EOS>'


def build_vocab(names):
    """Build character-level vocabulary from a list of name strings."""
    chars = set()
    for name in names:
        chars.update(name.strip())
    vocab = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + sorted(chars)
    char2idx = {ch: idx for idx, ch in enumerate(vocab)}
    idx2char = {idx: ch for ch, idx in char2idx.items()}
    return vocab, char2idx, idx2char


def load_names(filepath):
    """Load names from a text file (one name per line, stripped)."""
    with open(filepath, 'r', encoding='utf-8') as f:
        names = [line.strip() for line in f if line.strip()]
    return names


class NameDataset(Dataset):
    """
    Each sample is (input_indices, target_indices) where:
      input  = [SOS] + chars
      target = chars + [EOS]
    """
    def __init__(self, names, char2idx):
        self.samples = []
        sos = char2idx[SOS_TOKEN]
        eos = char2idx[EOS_TOKEN]
        for name in names:
            indices = [char2idx[ch] for ch in name.strip() if ch in char2idx]
            if indices:
                inp = [sos] + indices
                tgt = indices + [eos]
                self.samples.append((inp, tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        inp, tgt = self.samples[idx]
        return torch.tensor(inp, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate_fn(batch):
    """Pad sequences in a batch to the same length."""
    inputs, targets = zip(*batch)
    max_len = max(x.size(0) for x in inputs)
    padded_inputs  = torch.zeros(len(inputs),  max_len, dtype=torch.long)
    padded_targets = torch.zeros(len(targets), max_len, dtype=torch.long)
    for i, (inp, tgt) in enumerate(zip(inputs, targets)):
        padded_inputs[i,  :inp.size(0)] = inp
        padded_targets[i, :tgt.size(0)] = tgt
    return padded_inputs, padded_targets


def decode_sequence(indices, idx2char):
    """Convert index list back to a name string (stop at EOS)."""
    chars = []
    for idx in indices:
        ch = idx2char.get(idx, '')
        if ch in (EOS_TOKEN, PAD_TOKEN, SOS_TOKEN):
            break
        chars.append(ch)
    return ''.join(chars)
