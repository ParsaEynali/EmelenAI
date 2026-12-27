# EmelenAI

EmelenAI is a Python byte-level chat model with exactly **50,000,000 parameters**. It includes a decoder-only transformer, UTF-8 byte tokenizer, training command, and interactive chat command.

The repository does not include pretrained weights. The model starts with random weights and must be trained on your own text before it can produce meaningful responses.

## Architecture

| Component | Value |
| --- | ---: |
| Vocabulary | 260 byte and special tokens |
| Model width | 704 |
| Attention heads | 8 |
| Decoder layers | 8 |
| Feed-forward width | 2880 |
| Context length | 2048 tokens |
| Parameters | 50,000,000 |

The output logits use the token embedding matrix directly, so input and output embeddings are tied.

| Parameter group | Count |
| --- | ---: |
| Token embeddings | 183,040 |
| Position embeddings | 1,441,792 |
| Eight decoder layers | 48,373,760 |
| Final layer normalization | 1,408 |
| **Total** | **50,000,000** |

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests verify the exact parameter count, output shapes, causal masking, generation, and UTF-8 tokenizer round trips.

## Train

Create a UTF-8 text file such as `data.txt`. For chat behavior, use conversational turns:

```text
user: Hello
assistant: Hi! How can I help you?
user: What can you do?
assistant: I can answer questions and help with writing.
```

Then run:

```bash
python -m emelenai.train \
  --data data.txt \
  --output checkpoints/chat.pt \
  --epochs 10 \
  --batch-size 4 \
  --seq-len 256
```

Use a GPU when available. Meaningful chat behavior generally requires a large, relevant dataset and enough training to reduce loss before inference.

## Chat

```bash
python -m emelenai.chat --checkpoint checkpoints/chat.pt --temperature 0.8
```

Type `quit` or `exit` to stop. Set `--temperature 0` for deterministic greedy decoding.
