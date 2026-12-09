def make_tiny_model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class TinyTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text, **kwargs):
            data = text.encode("utf-8")[-32:]
            return [2 + value % 30 for value in data]

        def decode(self, tokens, **kwargs):
            # Give the local smoke test both rewards without external weights.
            return f"#### {int(tokens[0] % 2)}"

    settings = Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        pad_token_id=0, eos_token_id=1, bos_token_id=2,
    )
    return Qwen3ForCausalLM(settings), TinyTokenizer()


def tiny_manifest(config):
    from .io import fingerprint

    splits = {
        "train": [{"id": f"tiny:{i}", "question": f"Check {i}?", "answer": "1"}
                  for i in range(96)],
        "dev": [{"id": f"tiny-dev:{i}", "question": f"Dev check {i}?", "answer": "1"}
                for i in range(4)],
    }
    payload = {"schema": 1, "revisions": config["data"], "splits": splits}
    return {**payload, "sha256": fingerprint(payload)}
