"""
generate.py – Sample names from a trained model checkpoint.

Usage:
  python generate.py --model rnn       --n 200 [--temp 0.8] [--max_len 20]
  python generate.py --model blstm     --n 200
  python generate.py --model attention --n 200

Output written to: generated/<model>_names.txt
"""

import argparse
import os
import json
import torch
import torch.nn.functional as F

from model_rnn          import VanillaRNN
from model_blstm        import BiLSTM
from model_rnn_attention import RNNAttention

CKPT_DIR = 'checkpoints'
GEN_DIR  = 'generated'

SOS_TOKEN = '<SOS>'
EOS_TOKEN = '<EOS>'
PAD_TOKEN = '<PAD>'


# -----------------------------------------------------------------------
def load_model_and_vocab(model_name):
    ckpt_path  = os.path.join(CKPT_DIR, f'{model_name}_best.pt')
    vocab_path = os.path.join(CKPT_DIR, f'{model_name}_vocab.json')

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}\n"
                                f"Run: python train.py --model {model_name}")

    ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    vocab_data = json.load(open(vocab_path))

    vocab    = vocab_data['vocab']
    char2idx = vocab_data['char2idx']
    idx2char = {int(k): v for k, v in vocab_data['idx2char'].items()}
    vocab_size = len(vocab)

    if model_name == 'rnn':
        model = VanillaRNN(vocab_size, embed_dim=64, hidden_size=256, num_layers=1)
    elif model_name == 'blstm':
        model = BiLSTM(vocab_size, embed_dim=64, hidden_size=128, num_layers=2, dropout=0.0)
    elif model_name == 'attention':
        model = RNNAttention(vocab_size, embed_dim=64, hidden_size=256, attn_size=128)

    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, char2idx, idx2char


# -----------------------------------------------------------------------
def sample_rnn(model, char2idx, idx2char, n, temperature, max_len, device):
    sos = char2idx[SOS_TOKEN]
    eos = char2idx[EOS_TOKEN]
    names = []
    with torch.no_grad():
        for _ in range(n):
            hidden = model.init_hidden(1, device)
            x = torch.tensor([[sos]], dtype=torch.long, device=device)
            chars = []
            for _ in range(max_len):
                logits, hidden = model(x, hidden)
                probs = F.softmax(logits[0, -1] / temperature, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos:
                    break
                ch = idx2char.get(idx, '')
                if ch not in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN):
                    chars.append(ch)
                x = torch.tensor([[idx]], dtype=torch.long, device=device)
            names.append(''.join(chars))
    return names


def sample_blstm(model, char2idx, idx2char, n, temperature, max_len, device):
    """
    BLSTM is trained bidirectionally, but we generate autoregressively
    using only the forward pass (teacher-forcing context = previous tokens).
    We feed the sequence so far and take the last timestep's prediction.
    """
    sos = char2idx[SOS_TOKEN]
    eos = char2idx[EOS_TOKEN]
    names = []
    with torch.no_grad():
        for _ in range(n):
            generated = [sos]
            for _ in range(max_len):
                x = torch.tensor([generated], dtype=torch.long, device=device)
                logits, _ = model(x)             # (1, T, V)
                probs = F.softmax(logits[0, -1] / temperature, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos:
                    break
                generated.append(idx)
            name = ''.join(idx2char.get(i, '') for i in generated[1:]
                           if idx2char.get(i, '') not in
                           (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN))
            names.append(name)
    return names


def sample_attention(model, char2idx, idx2char, n, temperature, max_len, device):
    sos = char2idx[SOS_TOKEN]
    eos = char2idx[EOS_TOKEN]
    names = []
    with torch.no_grad():
        for _ in range(n):
            generated = [sos]
            for _ in range(max_len):
                x = torch.tensor([generated], dtype=torch.long, device=device)
                logits, _, _ = model(x)           # (1, T, V)
                probs = F.softmax(logits[0, -1] / temperature, dim=-1)
                idx = torch.multinomial(probs, 1).item()
                if idx == eos:
                    break
                generated.append(idx)
            name = ''.join(idx2char.get(i, '') for i in generated[1:]
                           if idx2char.get(i, '') not in
                           (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN))
            names.append(name)
    return names


# -----------------------------------------------------------------------
SAMPLERS = {
    'rnn':       sample_rnn,
    'blstm':     sample_blstm,
    'attention': sample_attention,
}


def generate(args):
    os.makedirs(GEN_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, char2idx, idx2char = load_model_and_vocab(args.model)
    model.to(device)

    sampler = SAMPLERS[args.model]
    names   = sampler(model, char2idx, idx2char,
                      args.n, args.temp, args.max_len, device)

    # Capitalise first letter (names convention)
    names = [n.capitalize() for n in names if n]

    out_path = os.path.join(GEN_DIR, f'{args.model}_names.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(names))

    print(f"Generated {len(names)} names → {out_path}")
    print("Sample (first 20):")
    for nm in names[:20]:
        print(f"  {nm}")


# -----------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',   type=str,   required=True,
                        choices=['rnn', 'blstm', 'attention'])
    parser.add_argument('--n',       type=int,   default=200)
    parser.add_argument('--temp',    type=float, default=0.8,
                        help='Sampling temperature (lower = more conservative)')
    parser.add_argument('--max_len', type=int,   default=20,
                        help='Maximum generated name length')
    args = parser.parse_args()
    generate(args)
