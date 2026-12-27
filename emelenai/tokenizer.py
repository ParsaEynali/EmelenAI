PAD_TOKEN_ID = 256
BOS_TOKEN_ID = 257
EOS_TOKEN_ID = 258
UNK_TOKEN_ID = 259
VOCAB_SIZE = 260


class ByteTokenizer:
    vocab_size = VOCAB_SIZE
    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID
    unk_token_id = UNK_TOKEN_ID

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        token_ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [self.bos_token_id, *token_ids, self.eos_token_id]
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        byte_values = [
            token_id for token_id in token_ids if 0 <= token_id <= 255
        ]
        return bytes(byte_values).decode("utf-8", errors="replace")
