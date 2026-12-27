import unittest

import torch

from emelenai.model import ChatTransformer, ModelConfig, TARGET_PARAMETER_COUNT, generate
from emelenai.tokenizer import BOS_TOKEN_ID


class ChatTransformerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = ChatTransformer(ModelConfig())
        cls.model.eval()

    def test_exact_parameter_count(self):
        self.assertEqual(self.model.parameter_count(), TARGET_PARAMETER_COUNT)
        self.assertEqual(self.model.parameter_count(), 50_000_000)

    def test_forward_shape(self):
        input_ids = torch.tensor(
            [
                [BOS_TOKEN_ID, 65, 66, 67],
                [BOS_TOKEN_ID, 68, 69, 70],
            ],
            dtype=torch.long,
        )
        with torch.no_grad():
            logits = self.model(input_ids)
        self.assertEqual(logits.shape, (2, 4, 260))
        self.assertTrue(torch.isfinite(logits).all())

    def test_causal_mask_preserves_past_logits(self):
        input_ids = torch.tensor([[BOS_TOKEN_ID, 65, 66, 67]], dtype=torch.long)
        changed_ids = input_ids.clone()
        changed_ids[0, 3] = 68
        with torch.no_grad():
            logits = self.model(input_ids)
            changed_logits = self.model(changed_ids)
        self.assertTrue(
            torch.allclose(logits[0, :3], changed_logits[0, :3], atol=1e-5)
        )

    def test_generate_returns_new_tokens(self):
        generated = generate(
            self.model,
            [BOS_TOKEN_ID, 65],
            max_new_tokens=2,
            temperature=0,
            eos_token_id=None,
        )
        self.assertEqual(len(generated), 2)


if __name__ == "__main__":
    unittest.main()
