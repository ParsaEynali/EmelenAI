import argparse
from dataclasses import asdict
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .model import ChatTransformer, ModelConfig
from .tokenizer import ByteTokenizer, PAD_TOKEN_ID


class TextSequenceDataset(Dataset):
    def __init__(self, text: str, seq_len: int, tokenizer: ByteTokenizer):
        token_ids = tokenizer.encode(text)
        self.sequences = []
        for start in range(0, len(token_ids) - 1, seq_len):
            chunk = token_ids[start : start + seq_len + 1]
            if len(chunk) >= 2:
                self.sequences.append((chunk[:-1], chunk[1:]))
        if not self.sequences:
            raise ValueError("Training text must contain at least two tokens")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids, target_ids = self.sequences[index]
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )


def collate_batch(batch):
    max_length = max(input_ids.shape[0] for input_ids, _ in batch)
    inputs = torch.full(
        (len(batch), max_length),
        PAD_TOKEN_ID,
        dtype=torch.long,
    )
    targets = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for row, (input_ids, target_ids) in enumerate(batch):
        length = input_ids.shape[0]
        inputs[row, :length] = input_ids
        targets[row, :length] = target_ids
    return inputs, targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the EmelenAI chat model")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/chat.pt"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.seq_len < 1:
        raise ValueError("epochs, batch-size, and seq-len must be positive")
    if args.seq_len > ModelConfig().max_seq_len:
        raise ValueError("seq-len cannot exceed the model context length")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    text = args.data.read_text(encoding="utf-8")
    if not text:
        raise ValueError("Training data cannot be empty")
    tokenizer = ByteTokenizer()
    dataset = TextSequenceDataset(text, args.seq_len, tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChatTransformer().to(device)
    print(f"Parameters: {model.parameter_count():,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for input_ids, targets in loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            key_padding_mask = input_ids.eq(PAD_TOKEN_ID)
            logits = model(input_ids, key_padding_mask=key_padding_mask)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        average_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{args.epochs} - loss: {average_loss:.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
        },
        args.output,
    )
    print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
