"""
model_rnn.py – Vanilla RNN character-level language model.

Architecture:
  Embedding(vocab_size, embed_dim)
  → nn.RNN(embed_dim, hidden_size, num_layers, batch_first=True)
  → Linear(hidden_size, vocab_size)

Hyperparameters:
  embed_dim   = 64
  hidden_size = 256
  num_layers  = 1
  dropout     = 0.0   (single layer → no inter-layer dropout)
  learning_rate = 1e-3
"""

import torch
import torch.nn as nn


class VanillaRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64,
                 hidden_size: int = 256, num_layers: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn       = nn.RNN(embed_dim, hidden_size, num_layers,
                                batch_first=True, nonlinearity='tanh')
        self.fc        = nn.Linear(hidden_size, vocab_size)

    # ------------------------------------------------------------------
    def forward(self, x, hidden=None):
        """
        x      : (batch, seq_len)  – token indices
        hidden : (num_layers, batch, hidden_size) or None
        Returns
          logits : (batch, seq_len, vocab_size)
          hidden : updated hidden state
        """
        emb    = self.embedding(x)               # (B, T, embed_dim)
        out, hidden = self.rnn(emb, hidden)      # out: (B, T, H)
        logits = self.fc(out)                    # (B, T, vocab_size)
        return logits, hidden

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size: int, device):
        return torch.zeros(self.num_layers, batch_size,
                           self.hidden_size, device=device)

    # ------------------------------------------------------------------
    @staticmethod
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
