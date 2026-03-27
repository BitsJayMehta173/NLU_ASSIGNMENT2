"""
model_blstm.py – Bidirectional LSTM character-level language model.

Architecture:
  Embedding(vocab_size, embed_dim)
  → nn.LSTM(embed_dim, hidden_size, num_layers, bidirectional=True)
  → Linear(2 * hidden_size, vocab_size)

  Because the LSTM is bidirectional the effective feature dim at each
  timestep is 2*hidden_size.  Using teacher forcing during training
  lets the backward direction see future ground-truth characters, giving
  the model richer context for learning distributions over names.

Hyperparameters:
  embed_dim    = 64
  hidden_size  = 128   (256 total after bidirectional concat)
  num_layers   = 2
  dropout      = 0.3   (between layers)
  learning_rate = 1e-3
"""

import torch
import torch.nn as nn


class BiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64,
                 hidden_size: int = 128, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm      = nn.LSTM(embed_dim, hidden_size, num_layers,
                                 batch_first=True, bidirectional=True,
                                 dropout=dropout if num_layers > 1 else 0.0)
        # 2 * hidden_size because bidirectional
        self.fc        = nn.Linear(2 * hidden_size, vocab_size)
        self.dropout   = nn.Dropout(dropout)

    # ------------------------------------------------------------------
    def forward(self, x, hidden=None):
        """
        x      : (batch, seq_len)
        hidden : tuple (h, c) each (num_layers*2, batch, hidden_size) or None
        Returns
          logits : (batch, seq_len, vocab_size)
          hidden : updated (h, c)
        """
        emb             = self.dropout(self.embedding(x))  # (B, T, E)
        out, hidden     = self.lstm(emb, hidden)            # out: (B, T, 2H)
        logits          = self.fc(out)                      # (B, T, vocab)
        return logits, hidden

    # ------------------------------------------------------------------
    def init_hidden(self, batch_size: int, device):
        # bidirectional → num_directions = 2
        h = torch.zeros(self.num_layers * 2, batch_size,
                        self.hidden_size, device=device)
        c = torch.zeros_like(h)
        return (h, c)

    # ------------------------------------------------------------------
    @staticmethod
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
