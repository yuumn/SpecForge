import unittest
from types import SimpleNamespace

import torch

from sglang.srt.speculative.spec_trace import record_prefill, record_trace


class SpecTraceTest(unittest.TestCase):
    def check_top(self, entry, logits):
        ids = logits.argsort(descending=True)[:32]
        self.assertEqual(entry["token_ids"], ids.tolist())
        torch.testing.assert_close(
            torch.tensor(entry["probs"]), logits.softmax(-1)[ids], atol=1e-9, rtol=1e-5
        )

    def test_prefill_mixed_temperatures(self):
        logits = torch.arange(64).float().repeat(2, 1) / 64
        info = SimpleNamespace(
            is_all_greedy=False,
            is_any_greedy=True,
            temperatures=torch.tensor([[0.0], [0.5]]),
            top_ks=torch.tensor([1, 64]),
        )
        out = SimpleNamespace(next_token_logits=logits, customized_info={})
        record_prefill(out, info)
        greedy, sampled = out.customized_info["prefill_top_tokens"]
        self.check_top(greedy, logits[0])
        self.check_top(sampled, logits[1] * 2)
        self.assertLess(sum(sampled["probs"]), 0.99)

    def test_verify_positions_and_bonus(self):
        logits = torch.stack([torch.arange(64).roll(i) for i in range(6)]).float()
        logits[:, 13] = 80
        out = SimpleNamespace(next_token_logits=logits, customized_info=None)
        tokens = torch.tensor([[13, 1], [2, 3]])
        record_trace(out, None, tokens, torch.ones(2, 2), torch.tensor([2, 0]))
        full, rejected = out.customized_info["spec_trace"]
        for i, row in enumerate([full, rejected]):
            self.assertEqual(len(row["target_top_tokens"]), 2)
            for j, entry in enumerate(row["target_top_tokens"]):
                self.check_top(entry, logits[i * 3 + j])
        self.check_top(full["bonus_top_tokens"], logits[2])
        self.assertNotIn("bonus_top_tokens", rejected)
        self.assertGreater(full["p"][0], 0.99)
