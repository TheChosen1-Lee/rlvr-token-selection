import importlib.util
import tempfile
import unittest
from pathlib import Path

from rlvr.analysis import budget_estimate, match_time, paired_bootstrap
from rlvr.data import freeze_splits, read_manifest, training_order
from rlvr.io import write_json, write_jsonl
from rlvr.reward import verify


class RewardTests(unittest.TestCase):
    def test_twenty_hand_written_verifier_cases(self):
        cases = [
            ("#### 7", "7", (1, True)),
            ("Reasoning\n#### -7", "-7", (1, True)),
            ("#### −7", "-7", (1, True)),
            ("#### +7", "7", (1, True)),
            ("#### 1,250", "1250", (1, True)),
            ("#### $1,250.50", "1250.5", (1, True)),
            ("#### -£3.5", "-3.50", (1, True)),
            ("#### €-3.5", "-3.5", (1, True)),
            ("#### .5", "0.50", (1, True)),
            ("#### 2.0", "2", (1, True)),
            ("#### 5\n#### 7", "7", (1, True)),
            ("#### 7\n#### ?", "7", (0, False)),
            ("#### 7\n\nQuestion: Other\n#### 4", "7", (1, True)),
            ("Question: Other\n#### 7", "7", (0, False)),
            ("Answer: 7", "7", (0, False)),
            ("####", "7", (0, False)),
            ("#### 7.", "7", (0, False)),
            ("#### 7 apples", "7", (0, False)),
            ("#### 12,50", "1250", (0, False)),
            ("#### 8\r\n", "7", (0, True)),
        ]
        for generation, expected, result in cases:
            with self.subTest(generation=generation):
                self.assertEqual(verify(generation, expected), result)


class ManifestTests(unittest.TestCase):
    def test_disjoint_deterministic_partitions_and_digest(self):
        train = [{"question": f"Train {i}", "answer": "#### 2"} for i in range(10)]
        test = [{"question": f"Test {i}", "answer": "#### 2"} for i in range(9)]
        p1 = [
            {"id": 0, "instance": 0, "question": "P1", "answer": "Result. #### 4",
             "original_id": 3, "original_question": " test  3 "},
            {"id": 0, "instance": 1, "question": "Ignore", "answer": "#### 4"},
        ]
        revisions = {"gsm8k_revision": "a", "symbolic_revision": "b"}
        manifest = freeze_splits(train, test, p1, revisions, dev_size=4, test_size=8)
        self.assertNotIn("test:3", {row["id"] for row in manifest["splits"]["test"]})
        self.assertEqual(manifest["splits"]["p1"][0]["source_id"], "test:3")
        self.assertEqual(training_order(manifest, 17), training_order(manifest, 17))
        self.assertEqual(len(training_order(manifest, 17)), 6)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "manifest.json"
            write_json(output, manifest)
            self.assertEqual(read_manifest(output, {"data": revisions}), manifest)
            manifest["splits"]["dev"][0]["answer"] = "3"
            write_json(output, manifest)
            with self.assertRaisesRegex(ValueError, "hash"):
                read_manifest(output, {"data": revisions})

    def test_pairing_by_question_and_shared_time_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            left = Path(tmp) / "left.jsonl"
            right = Path(tmp) / "right.jsonl"
            for file, arm, reward in ((left, "LAG", [1, 1]), (right, "ENT", [0, 1])):
                write_jsonl(file, [{"id": "q", "rewards": reward}])
                write_json(file.with_suffix(".json"), {
                    "comparison": {"split": "dev"}, "seed": 17, "arm": arm,
                })
            record = paired_bootstrap([left], [right], 21)
            self.assertEqual(record["mean_difference"], 0.5)
            self.assertEqual(record["interval"], [0.5, 0.5])
        self.assertAlmostEqual(budget_estimate(12, [12] * 6)[2]["gpu_hours"], 2.112)

    def test_match_time_stride_and_every_update(self):
        identity = {"config": {"experiment": {"checkpoint_every": 4}}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm, sec in (("RAND", 20.0), ("LAG", 23.0)):
                run = root / arm
                (run / "checkpoints").mkdir(parents=True)
                (run / "history").mkdir(parents=True)
                write_json(run / "run.json", {
                    "seed": 17, "arm": arm, "start_update": 24,
                    "warmup_seconds": 500.0, "identity": identity,
                })
                for u in range(25, 33):
                    write_json(run / "metrics" / f"P_{u:04d}.json", {"wall_seconds": sec})
                    (run / "history" / f"P_{u:04d}.pt").write_bytes(b"h")
                    if u % 4 == 0:
                        (run / "checkpoints" / f"P_{u:04d}.pt").write_bytes(b"c")
            stride_sel = {r["arm"]: r["update"] for r in match_time([root / "RAND", root / "LAG"], 32)}
            exact_sel = {r["arm"]: r["update"] for r in match_time([root / "RAND", root / "LAG"], 32, every_update=True)}
            # Budget is 8 * 20 = 160s; LAG takes 23s/step -> 6 steps = P30 (138s <= 160s), stride-4 drops to P28.
            self.assertEqual(stride_sel, {"RAND": 32, "LAG": 28})
            self.assertEqual(exact_sel, {"RAND": 32, "LAG": 30})


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for tensor tests")
class TensorTests(unittest.TestCase):
    def test_direction_reranks_both_signs_at_lag_quota(self):
        import torch
        from rlvr.objective import select_direction

        original = torch.tensor([True, False, True, False, True, False])
        advantages = torch.tensor([1., 1., -1., -1., 0., 0.])
        change = torch.tensor([-4., 2., 3., -1., 5., -3.])
        rng = torch.Generator().manual_seed(17)
        align = select_direction(original, change, advantages, rng)
        oppose = select_direction(original, change, advantages, rng, align=False)
        self.assertEqual(align.nonzero().flatten().tolist(), [1, 3, 4])
        self.assertTrue(torch.equal(oppose, original))

    def test_global_top_k_and_seeded_ties(self):
        import torch
        from rlvr.objective import select_mask

        old = torch.arange(-10, 0, dtype=torch.float32)
        rng = torch.Generator().manual_seed(17)
        mask = select_mask("LOWP", old, 0.2, rng)
        self.assertEqual(mask.nonzero().flatten().tolist(), [0, 1])
        old.zero_()
        for arm in ("RAND", "ENT", "LOWP", "BASE", "LAG"):
            masks = [select_mask(arm, old, 0.2, torch.Generator().manual_seed(17),
                                 entropy=old, anchor=old) for _ in range(2)]
            self.assertTrue(torch.equal(*masks))
            self.assertEqual(int(masks[0].sum()), 2)

    def test_all_loss_and_gradients_match_microbatch_accumulation(self):
        import torch
        from rlvr.objective import grpo_loss, group_advantages

        actor = torch.tensor([-1.0, -1.4, -0.6, -1.8], requires_grad=True)
        old = torch.full((4,), -1.0)
        advantages = group_advantages(torch.tensor([1, 0, 0, 1]), 2, 1e-4)
        ratio = (actor - old).exp()
        expected = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
        expected.backward()
        expected_grad = actor.grad.clone()
        actor.grad = None
        pieces = [
            grpo_loss(actor[start:end], old[start:end], advantages[start:end],
                      torch.ones(end - start, dtype=torch.bool), 4, 0.2)
            for start, end in ((0, 1), (1, 4))
        ]
        for piece in pieces:
            piece.backward()
        torch.testing.assert_close(sum(pieces), expected)
        torch.testing.assert_close(actor.grad, expected_grad)
        torch.testing.assert_close(group_advantages(torch.zeros(2), 2, 1e-4), torch.zeros(2))

    def test_eos_padding_and_position_ids(self):
        from rlvr.policy import Response, colon_token_ids, decode_tokens, pack_responses, trim_response

        self.assertEqual(trim_response([8, 1, 1], {1}), ([8, 1], True))
        pieces = {
            10: "To answer the Question",
            11: ":",
            12: " 4 + 3 = 7.\n#### 7",
            13: "\n\n",
            14: "Question",
            15: " Next problem",
            151643: "<|endoftext|>",
        }

        class MockTokenizer:
            all_special_ids = [151643]

            def get_vocab(self):
                return {text: idx for idx, text in pieces.items()}

            def decode(self, tokens, skip_special_tokens=False, **kwargs):
                return "".join(
                    "" if skip_special_tokens and t == 151643 else pieces[t]
                    for t in tokens
                )

        tok = MockTokenizer()
        self.assertEqual(colon_token_ids(tok), {11})
        # Genuine EOS before any line-start Question: keeps the sampled EOS token.
        self.assertEqual(trim_response([12, 151643, 151643], {151643}, tok), ([12, 151643], True))
        # Mid-line 'Question:' is ignored; line-start '\n\nQuestion:' trims at ':' and drops post-stop pad/EOS 151643.
        sampled = [10, 11, 12, 13, 14, 11, 151643, 151643]
        trimmed, stopped = trim_response(sampled, {151643}, tok)
        self.assertEqual((trimmed, stopped), ([10, 11, 12, 13, 14, 11], True))
        self.assertEqual(verify(decode_tokens(tok, trimmed), "7"), (1, True))
        # Unfinished generation without EOS or line-start Question: stays unstopped.
        self.assertEqual(trim_response([10, 11, 12], {151643}, tok), ([10, 11, 12], False))

        rows = [
            Response("a", [6, 7], [8, 1], 0, False, True, False),
            Response("b", [9], [1], 1, True, True, False),
        ]
        ids, attention, pos, targets, valid = pack_responses(rows, 1, "cpu")
        self.assertEqual(ids.tolist(), [[6, 7, 8, 1], [1, 9, 1, 1]])
        self.assertEqual(attention.tolist(), [[1, 1, 1, 1], [0, 1, 1, 0]])
        self.assertEqual(pos.tolist(), [[0, 1, 2, 3], [1, 0, 1, 1]])
        self.assertEqual(targets[valid].tolist(), [8, 1, 1])

    def test_logprobs_causal_shift_padding_temperature_and_ent_vs_lowp(self):
        from types import SimpleNamespace
        import torch
        import torch.nn.functional as F
        from rlvr.objective import select_mask
        from rlvr.policy import Policy, Response

        vocab = 16
        temp = 0.9
        # Deterministic mock causal LM whose logits depend only on (token_id, position_id)
        table = torch.Generator().manual_seed(2026)
        emb = torch.randn(vocab, vocab, generator=table)

        class MockCausalLM:
            def __call__(self, input_ids, attention_mask, position_ids, logits_to_keep=None, use_cache=False):
                # Mask ignored positions with extreme values to catch any leakage into valid response logits.
                logits = emb[input_ids] + 0.1 * position_ids.unsqueeze(-1).float()
                logits = logits.masked_fill(attention_mask.unsqueeze(-1) == 0, 1e4)
                if logits_to_keep is not None:
                    logits = logits[:, -logits_to_keep:, :]
                return SimpleNamespace(logits=logits)

        rows = [
            Response("q1", [3, 4, 5], [6, 7, 8], 1, True, False, False),
            Response("q2", [9], [10, 11], 0, True, True, False),
        ]
        shim = SimpleNamespace(model=MockCausalLM(), pad_id=0, device=torch.device("cpu"), temperature=temp)
        sampled, entropy = Policy.logprobs(shim, rows, entropy=True)

        # Independent naive unbatched reference using F.log_softmax(logits / temp)
        ref_sampled, ref_entropy = [], []
        for row in rows:
            seq = torch.tensor(row.prompt + row.tokens)
            pos = torch.arange(seq.numel())
            logits = (emb[seq] + 0.1 * pos.unsqueeze(-1).float())[len(row.prompt) - 1:-1] / temp
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            tok = torch.tensor(row.tokens)
            ref_sampled.append(log_p.gather(-1, tok.unsqueeze(-1)).squeeze(-1))
            ref_entropy.append(-(probs * log_p).sum(dim=-1))
        torch.testing.assert_close(sampled, torch.cat(ref_sampled), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(entropy, torch.cat(ref_entropy), atol=1e-5, rtol=1e-5)

        # Verify ENT and LOWP select distinct tokens when a low-entropy position samples a rare outlier.
        sharp_old = torch.tensor([-0.01, -0.01, -0.01, -6.5, -0.60])      # idx 3 is low-prob outlier
        sharp_ent = torch.tensor([0.05, 0.05, 0.05, 0.02, 0.69])          # idx 4 is genuine high-entropy
        ent_mask = select_mask("ENT", sharp_old, 0.2, torch.Generator().manual_seed(17), entropy=sharp_ent)
        lowp_mask = select_mask("LOWP", sharp_old, 0.2, torch.Generator().manual_seed(17))
        self.assertEqual(ent_mask.nonzero().flatten().tolist(), [4])
        self.assertEqual(lowp_mask.nonzero().flatten().tolist(), [3])
