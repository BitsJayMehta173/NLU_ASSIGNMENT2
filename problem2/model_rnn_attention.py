"""
model_rnn_attention.py – RNN with additive (Bahdanau-style) attention.

Architecture:
  Encoder:
    Embedding(vocab_size, embed_dim)
    → nn.RNN (encoder_rnn) produces all hidden states H

  At each decoder step t:
    1. Attention scores  e_t = tanh(W_h * H  +  W_s * s_{t-1})  · v
    2. Weights           α_t = softmax(e_t)
    3. Context           c_t = Σ α_t * H
    4. Decoder input     [emb_t ; c_t]  → nn.RNN (decoder_rnn) → s_t
    5. Output            fc(s_t)

Hyperparameters:
  embed_dim    = 64
  hidden_size  = 256
  attn_size    = 128   (attention projection dimension)
  num_layers   = 1
  learning_rate = 1e-3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNNAttention(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64,
                 hidden_size: int = 256, attn_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size

        self.embedding   = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Encoder – single-layer unidirectional RNN
        self.encoder_rnn = nn.RNN(embed_dim, hidden_size,
                                  batch_first=True, nonlinearity='tanh')

        # Additive attention projections
        #   W_h projects encoder hidden states   : (H → attn_size)
        #   W_s projects decoder previous state  : (H → attn_size)
        #   v   scores the combined query        : (attn_size → 1)
        self.W_h = nn.Linear(hidden_size, attn_size, bias=False)
        self.W_s = nn.Linear(hidden_size, attn_size, bias=False)
        self.v   = nn.Linear(attn_size,  1,          bias=False)

        # Decoder – input is [embed ; context]
        self.decoder_rnn = nn.RNN(embed_dim + hidden_size, hidden_size,
                                  batch_first=True, nonlinearity='tanh')

        self.fc = nn.Linear(hidden_size, vocab_size)

    # ------------------------------------------------------------------
    def _attention(self, encoder_outputs, decoder_hidden):
        """
        encoder_outputs : (B, T_enc, H)
        decoder_hidden  : (1, B, H)
        Returns
          context        : (B, 1, H)
          attn_weights   : (B, 1, T_enc)
        """
        # Expand decoder hidden for broadcasting: (B, 1, H)
        s = decoder_hidden.permute(1, 0, 2)           # (B, 1, H)

        # Energy: (B, T_enc, attn_size)
        energy = torch.tanh(
            self.W_h(encoder_outputs) +               # (B, T_enc, A)
            self.W_s(s)                               # (B, 1, A) – broadcast
        )
        # Score: (B, T_enc, 1) → squeeze → (B, T_enc)
        scores = self.v(energy).squeeze(-1)           # (B, T_enc)
        attn_w = F.softmax(scores, dim=-1).unsqueeze(1)  # (B, 1, T_enc)

        # Context: (B, 1, H)
        context = torch.bmm(attn_w, encoder_outputs)
        return context, attn_w

    # ------------------------------------------------------------------
    def forward(self, x, encoder_hidden=None, decoder_hidden=None):
        """
        x               : (batch, seq_len)   – full teacher-forced sequence
        encoder_hidden  : initial encoder hidden (or None)
        decoder_hidden  : initial decoder hidden (or None)

        Returns
          logits         : (batch, seq_len, vocab_size)
          encoder_hidden : final encoder hidden state
          decoder_hidden : final decoder hidden state
        """
        B, T = x.size()
        emb  = self.embedding(x)                          # (B, T, E)

        # --- Encode full sequence ---
        enc_out, encoder_hidden = self.encoder_rnn(emb, encoder_hidden)
        # enc_out : (B, T, H)

        # --- Decode step-by-step with attention ---
        if decoder_hidden is None:
            decoder_hidden = encoder_hidden               # warm-start

        logits_list = []
        for t in range(T):
            emb_t   = emb[:, t:t+1, :]                   # (B, 1, E)
            context, _ = self._attention(enc_out, decoder_hidden)
            dec_in  = torch.cat([emb_t, context], dim=-1) # (B, 1, E+H)
            dec_out, decoder_hidden = self.decoder_rnn(dec_in, decoder_hidden)
            logit_t = self.fc(dec_out)                    # (B, 1, V)
            logits_list.append(logit_t)

        logits = torch.cat(logits_list, dim=1)            # (B, T, V)
        return logits, encoder_hidden, decoder_hidden

    # ------------------------------------------------------------------
    def init_encoder_hidden(self, batch_size: int, device):
        return torch.zeros(1, batch_size, self.hidden_size, device=device)

    # ------------------------------------------------------------------
    @staticmethod
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
