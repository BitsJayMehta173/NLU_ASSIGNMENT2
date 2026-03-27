"""
train.py – Unified training entry point for all three models.

Usage:
  python train.py --model rnn        [--epochs 100] [--batch 64] [--lr 1e-3]
  python train.py --model blstm      [--epochs 100] [--batch 64] [--lr 1e-3]
  python train.py --model attention  [--epochs 100] [--batch 64] [--lr 1e-3]

Checkpoints saved to: checkpoints/<model>_best.pt
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_utils   import load_names, build_vocab, NameDataset, collate_fn
from model_rnn         import VanillaRNN
from model_blstm       import BiLSTM
from model_rnn_attention import RNNAttention

# -----------------------------------------------------------------------
DATA_FILE = 'TrainingNames.txt'
CKPT_DIR  = 'checkpoints'


def get_model(name: str, vocab_size: int, device):
    if name == 'rnn':
        return VanillaRNN(vocab_size, embed_dim=64,
                          hidden_size=256, num_layers=1).to(device)
    elif name == 'blstm':
        return BiLSTM(vocab_size, embed_dim=64,
                      hidden_size=128, num_layers=2, dropout=0.3).to(device)
    elif name == 'attention':
        return RNNAttention(vocab_size, embed_dim=64,
                            hidden_size=256, attn_size=128).to(device)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose rnn | blstm | attention")


# -----------------------------------------------------------------------
def train_step_rnn(model, batch_x, batch_y, device):
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    h = model.init_hidden(batch_x.size(0), device)
    logits, _ = model(batch_x, h)
    return logits, batch_y


def train_step_blstm(model, batch_x, batch_y, device):
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    h = model.init_hidden(batch_x.size(0), device)
    logits, _ = model(batch_x, h)
    return logits, batch_y


def train_step_attention(model, batch_x, batch_y, device):
    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
    logits, _, _ = model(batch_x)
    return logits, batch_y


# -----------------------------------------------------------------------
def train(args):
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    names = load_names(DATA_FILE)
    vocab, char2idx, idx2char = build_vocab(names)
    vocab_size = len(vocab)
    print(f"  Vocabulary size : {vocab_size}")
    print(f"  Training names  : {len(names)}")

    # Save vocab for generation
    import json
    with open(os.path.join(CKPT_DIR, f'{args.model}_vocab.json'), 'w') as f:
        json.dump({'vocab': vocab, 'char2idx': char2idx, 'idx2char': {str(k): v for k, v in idx2char.items()}}, f)

    dataset = NameDataset(names, char2idx)
    loader  = DataLoader(dataset, batch_size=args.batch,
                         shuffle=True, collate_fn=collate_fn, drop_last=False)

    # Model
    model = get_model(args.model, vocab_size, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model           : {args.model.upper()}")
    print(f"  Trainable params: {n_params:,}")

    optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler  = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    criterion  = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD

    best_loss = float('inf')

    step_fn = {
        'rnn':       train_step_rnn,
        'blstm':     train_step_blstm,
        'attention': train_step_attention,
    }[args.model]

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            logits, targets = step_fn(model, batch_x, batch_y, device)
            # logits : (B, T, V) → reshape for CrossEntropyLoss
            loss = criterion(logits.reshape(-1, vocab_size),
                             targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  [Epoch {epoch:4d}/{args.epochs}]  loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt = {
                'epoch':      epoch,
                'model_name': args.model,
                'vocab_size': vocab_size,
                'state_dict': model.state_dict(),
                'loss':       best_loss,
            }
            torch.save(ckpt, os.path.join(CKPT_DIR, f'{args.model}_best.pt'))

    print(f"\nTraining done. Best loss: {best_loss:.4f}")
    print(f"Checkpoint: {CKPT_DIR}/{args.model}_best.pt")


# -----------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train character-level name generation models.')
    parser.add_argument('--model',  type=str,   required=True,
                        choices=['rnn', 'blstm', 'attention'])
    parser.add_argument('--epochs', type=int,   default=100)
    parser.add_argument('--batch',  type=int,   default=64)
    parser.add_argument('--lr',     type=float, default=1e-3)
    args = parser.parse_args()
    train(args)
