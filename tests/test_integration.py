import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rlvr.io import read_json, read_jsonl


HAS_TRAINING_PACKAGES = all(
    importlib.util.find_spec(name) for name in ("torch", "transformers", "accelerate", "peft")
)


@unittest.skipUnless(HAS_TRAINING_PACKAGES, "Install the training dependencies for the CPU integration test")
class IntegrationTests(unittest.TestCase):
    def test_qwen_peft_all_arms_checkpoint_resume_and_evaluation(self):
        import torch
        from rlvr.evaluation import evaluate
        from rlvr.policy import Policy, Response, pack_responses
        from rlvr.probes import run_probes
        from rlvr.tiny import tiny_manifest
        from rlvr.training import adapter_path, load_tensor_file, metric_path, train

        torch.set_num_threads(1)
        config = read_json("configs/default.json")
        config["rollout"].update(prompts_per_round=2, samples_per_prompt=4,
                                 generation_batch=4, max_new_tokens=5)
        config["experiment"].update(warmup=2, lag=1, checkpoint_every=1)
        manifest = tiny_manifest(config)
        prompt = Path("configs/prompt.txt").read_text(encoding="utf-8").strip()

        policy = Policy.from_config(config, prompt, tiny=True)
        short_batch = [
            Response("a", [2, 3, 4], [5, 1], 0, True, True, False),
            Response("b", [2, 4], [1], 1, True, True, False),
        ]
        with torch.no_grad():
            ids, attention, pos, targets, valid = pack_responses(short_batch, 0, "cpu")
            all_logits = policy.model(input_ids=ids, attention_mask=attention, position_ids=pos,
                                      use_cache=False).logits
            aligned = all_logits[:, -3:-1][valid] / config["rollout"]["temperature"]
            gold = aligned.log_softmax(-1).gather(-1, targets[valid].unsqueeze(-1)).flatten()
            actual, _ = policy.logprobs(short_batch)
            torch.testing.assert_close(gold, actual)
            anchor, _ = policy.score(short_batch, 2, anchor=policy.adapter_state())
            torch.testing.assert_close(anchor, actual)

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            warm = tmp / "warm"

            def run(root, until, arm="ALL", fork=None, resume=False):
                train(config, prompt, manifest, SimpleNamespace(
                    out=root, until=until, arm=arm, seed=17, fork=fork, resume=resume,
                    trace=True, max_hours=None, tiny=True,
                ))

            run(warm, 2)
            run(warm, 4, resume=True)
            uninterrupted = tmp / "uninterrupted"
            run(uninterrupted, 4)
            expected = load_tensor_file(adapter_path(uninterrupted, 4))
            torch.testing.assert_close(load_tensor_file(adapter_path(warm, 4)), expected)
            self.assertTrue(any(
                not value.equal(load_tensor_file(adapter_path(warm, 0))[name])
                for name, value in expected.items()
            ))
            for arm in ("ALL", "RAND", "ENT", "LOWP", "BASE", "LAG", "ALIGN"):
                root = tmp / arm
                run(root, 3, arm=arm, fork=warm)
                metric = read_json(metric_path(root, 3))
                expected_count = metric["valid_tokens"]
                if arm != "ALL":
                    expected_count = max(1, expected_count // 5)
                self.assertEqual(metric["selected_tokens"], expected_count)
                self.assertLess(metric["max_abs_actor_minus_rollout_logp"], 1e-5)
                self.assertEqual(metric["question_ids"], read_json(metric_path(warm, 3))["question_ids"])
            lag = read_json(metric_path(tmp / "LAG", 3))
            align = read_json(metric_path(tmp / "ALIGN", 3))
            self.assertEqual(lag["selected_advantage_fraction"], align["selected_advantage_fraction"])
            rows = tmp / "eval.jsonl"
            summary = evaluate(config, prompt, manifest, SimpleNamespace(
                run=warm, update=4, split="dev", limit=2, samples=2, out=rows,
            ))
            self.assertIn("avg@2", summary)
            self.assertEqual(len(read_jsonl(rows)), 2)
            results = run_probes(config, prompt, manifest, SimpleNamespace(
                run=warm, updates=[2], replay=True, batches=1, out=tmp / "probe.json",
            ))
            self.assertEqual(results["probe_batches"], 1)
            run(warm, 18, resume=True)
            study_file = tmp / "study.json"
            run_probes(config, prompt, manifest, SimpleNamespace(
                run=warm, updates=[16, 17], replay=True, batches=1,
                calibration_batches=1, out=study_file,
            ))
            study = read_json(study_file)
            self.assertEqual(len(study["adaptive_retention"]["held_out"]["rows"]), 1)
            self.assertIn("K16_LAG/ALIGN", study["batches"][0]["overlap"])
            self.assertIn("0.4", study["batches"][0]["retention_sweep"])
