import argparse
from pathlib import Path

import torch

from .model import ChatTransformer, ModelConfig, generate
from .tokenizer import ByteTokenizer, BOS_TOKEN_ID, EOS_TOKEN_ID


def load_model(checkpoint_path: Path, device: torch.device) -> ChatTransformer:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    config = ModelConfig(**checkpoint["model_config"])
    model = ChatTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with EmelenAI")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    tokenizer = ByteTokenizer()
    print("Chat ready. Type 'quit' to exit.")
    while True:
        try:
            user_input = input("you: ")
        except EOFError:
            break
        if user_input.strip().lower() in {"quit", "exit"}:
            break
        if not user_input.strip():
            continue
        prompt = f"user: {user_input}\nassistant:"
        prompt_ids = [
            BOS_TOKEN_ID,
            *tokenizer.encode(prompt, add_special_tokens=False),
        ]
        new_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            eos_token_id=EOS_TOKEN_ID,
        )
        response = tokenizer.decode(new_ids).strip()
        print(f"assistant: {response}")


if __name__ == "__main__":
    main()
