import unittest

from emelenai.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    VOCAB_SIZE,
    ByteTokenizer,
)


class ByteTokenizerTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_vocab_size(self):
        self.assertEqual(self.tokenizer.vocab_size, VOCAB_SIZE)
        self.assertEqual(VOCAB_SIZE, 260)

    def test_unicode_round_trip_with_special_tokens(self):
        text = "Hello, 世界! 🚀"
        token_ids = self.tokenizer.encode(text)
        self.assertEqual(token_ids[0], BOS_TOKEN_ID)
        self.assertEqual(token_ids[-1], EOS_TOKEN_ID)
        self.assertEqual(self.tokenizer.decode(token_ids), text)

    def test_encode_without_special_tokens(self):
        text = "chat"
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        self.assertEqual(token_ids, list(text.encode("utf-8")))
        self.assertEqual(self.tokenizer.decode(token_ids), text)


if __name__ == "__main__":
    unittest.main()
