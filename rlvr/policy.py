from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch

from .io import stable_seed
from .reward import NEXT_QUESTION, verify


ACTOR = "default"
HISTORY = "history"


@dataclass(frozen=True)
class Response:
    question_id: str
    prompt: list[int]
    tokens: list[int]
    reward: int
    parsed: bool
    eos: bool
    at_limit: bool


def decode_tokens(tokenizer, tokens):
    return tokenizer.decode(
        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def colon_token_ids(tokenizer):
    if not hasattr(tokenizer, "get_vocab"):
        return None
    special = set(getattr(tokenizer, "all_special_ids", ()))
    return {
        token_id for token, token_id in tokenizer.get_vocab().items()
        if token_id not in special and ":" in token
    }


def trim_response(tokens, eos_ids, tokenizer=None):
    eos = False
    for index, token in enumerate(tokens):
        if token in eos_ids:
            tokens = tokens[:index + 1]
            eos = True
            break
    if tokenizer is not None and tokens and NEXT_QUESTION.search(decode_tokens(tokenizer, tokens)):
        low, high = 1, len(tokens)
        while low < high:
            mid = (low + high) // 2
            if NEXT_QUESTION.search(decode_tokens(tokenizer, tokens[:mid])):
                high = mid
            else:
                low = mid + 1
        tokens = tokens[:low]
        eos = True
    return tokens, eos


def left_pad(sequences, pad_id):
    width = max(map(len, sequences))
    ids = [[pad_id] * (width - len(row)) + row for row in sequences]
    mask = [[0] * (width - len(row)) + [1] * len(row) for row in sequences]
    return ids, mask


def pack_responses(responses, pad_id, device):
    prompts, attention = left_pad([row.prompt for row in responses], pad_id)
    width = max(len(row.tokens) for row in responses)
    valid = [[True] * len(row.tokens) + [False] * (width - len(row.tokens)) for row in responses]
    targets = [row.tokens + [pad_id] * (width - len(row.tokens)) for row in responses]
    ids = torch.tensor([x + y for x, y in zip(prompts, targets)], device=device)
    attention = torch.tensor([x + y for x, y in zip(attention, valid)], device=device)
    position = attention.cumsum(-1) - 1
    position.masked_fill_(attention == 0, 1)  # Same convention as Transformers generate.
    return ids, attention, position, torch.tensor(targets, device=device), torch.tensor(
        valid, dtype=torch.bool, device=device
    )


class Policy:
    @classmethod
    def from_config(cls, config, prompt, *, tiny=False):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if tiny:
            from .tiny import make_tiny_model
            base, tokenizer = make_tiny_model()
            device = torch.device("cpu")
        else:
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("Expose one CUDA GPU with CUDA_VISIBLE_DEVICES")
            device = torch.device("cuda:0")
            model = config["model"]
            precision = model.get("precision", "bf16")
            if precision not in {"bf16", "fp16"}:
                raise ValueError("model.precision must be 'bf16' or 'fp16'")
            if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("BF16 precision requires native BF16 support; select FP16 on V100")
            torch_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])
            base = AutoModelForCausalLM.from_pretrained(
                model["id"],
                revision=model["revision"],
                torch_dtype=torch_dtype,
                attn_implementation="sdpa",
                device_map={"": 0},
                use_safetensors=True,
            )
        if base.config.model_type != "qwen3" or base.config.attention_dropout != 0:
            raise ValueError("Expected Qwen3 with zero attention dropout")
        if config["lora"]["lora_dropout"] != 0:
            raise ValueError("The synchronous actor and rollout require zero LoRA dropout")
        if config["model"]["gradient_checkpointing"]:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        lora = LoraConfig(task_type="CAUSAL_LM", **config["lora"])
        model = get_peft_model(base, lora, adapter_name=ACTOR)
        model.add_adapter(HISTORY, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
        # PEFT autocasts the first adapter when wrapping the low-precision base,
        # but add_adapter() does not apply that conversion to later adapters.
        # Keep historical LoRA weights in FP32 so loading an actor checkpoint
        # does not round it to the base model precision before scoring.
        model.base_model._cast_adapter_dtype(
            adapter_name=HISTORY, autocast_adapter_dtype=True
        )
        history_lora = [
            parameter for name, parameter in model.named_parameters()
            if HISTORY in name and "lora_" in name
        ]
        if not history_lora or any(parameter.dtype != torch.float32 for parameter in history_lora):
            raise RuntimeError("Expected FP32 historical LoRA parameters")
        model.set_adapter(ACTOR)
        return cls(model, tokenizer, device, config, prompt)

    def __init__(self, model, tokenizer, device, config, prompt):
        from transformers import GenerationConfig

        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.prompt = prompt
        self.pad_id = tokenizer.pad_token_id
        self.colon_ids = colon_token_ids(tokenizer)
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos)
        if not self.eos_ids:
            raise ValueError("Expected at least one EOS token")
        self.generation_batch = config["rollout"]["generation_batch"]
        self.temperature = config["rollout"]["temperature"]
        self.max_tokens = config["rollout"]["max_new_tokens"]
        self.generation = GenerationConfig(
            do_sample=True,
            temperature=self.temperature,
            top_p=1.0,
            top_k=0,
            max_new_tokens=self.max_tokens,
            pad_token_id=self.pad_id,
            eos_token_id=eos,
            bos_token_id=model.config.bos_token_id,
            use_cache=True,
        )
        self.actor_parameters = [param for param in model.parameters() if param.requires_grad]
        if not self.actor_parameters or any(p.dtype != torch.float32 for p in self.actor_parameters):
            raise RuntimeError("Expected FP32 trainable LoRA parameters")
        self.model.eval()

    def adapter_state(self):
        from peft import get_peft_model_state_dict

        state = get_peft_model_state_dict(
            self.model, adapter_name=ACTOR, save_embedding_layers=False
        )
        return {key: value.detach().to("cpu", copy=True) for key, value in state.items()}

    def load_adapter(self, state, name=ACTOR):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        expected = get_peft_model_state_dict(
            self.model, adapter_name=name, save_embedding_layers=False
        )
        if set(expected) != set(state) or any(
            state[key].shape != value.shape for key, value in expected.items()
        ):
            raise ValueError("Checkpoint adapter keys or tensor shapes differ")
        set_peft_model_state_dict(self.model, state, adapter_name=name)

    @contextmanager
    def anchor(self, state=None, *, base=False):
        if base:
            with self.model.disable_adapter():
                yield
            return
        if state is None:
            raise ValueError("Historical scoring requires an adapter state")
        self.load_adapter(state, HISTORY)
        self.model.set_adapter(HISTORY)
        try:
            yield
        finally:
            self.model.set_adapter(ACTOR)

    @torch.no_grad()
    def rollout(self, questions, count, seed):
        from transformers import StoppingCriteria, StoppingCriteriaList

        class NextQuestionStop(StoppingCriteria):
            def __init__(self, prompt_width, tokenizer, colon_ids):
                super().__init__()
                self.prompt_width = prompt_width
                self.tokenizer = tokenizer
                self.colon_ids = colon_ids
                self.stopped = None

            def __call__(self, input_ids, scores, **kwargs):
                batch_size = input_ids.shape[0]
                if self.stopped is None or len(self.stopped) != batch_size:
                    self.stopped = [False] * batch_size
                for row, token in enumerate(input_ids[:, -1].tolist()):
                    if not self.stopped[row] and (self.colon_ids is None or token in self.colon_ids):
                        generated = input_ids[row, self.prompt_width:].tolist()
                        if NEXT_QUESTION.search(decode_tokens(self.tokenizer, generated)):
                            self.stopped[row] = True
                return torch.tensor(self.stopped, dtype=torch.bool, device=input_ids.device)

        self.model.eval()
        requests = []
        for question in questions:
            prompt = self.prompt.format(question=question["question"])
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            requests.extend((question, ids) for _ in range(count))
        devices = [self.device.index] if self.device.type == "cuda" else []
        for start in range(0, len(requests), self.generation_batch):
            batch = requests[start:start + self.generation_batch]
            ids, mask = left_pad([prompt for _, prompt in batch], self.pad_id)
            stop = StoppingCriteriaList([
                NextQuestionStop(len(ids[0]), self.tokenizer, self.colon_ids)
            ])
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(stable_seed(seed, start))
                output = self.model.generate(
                    input_ids=torch.tensor(ids, device=self.device),
                    attention_mask=torch.tensor(mask, device=self.device),
                    generation_config=self.generation,
                    stopping_criteria=stop,
                )
            answers = output[:, len(ids[0]):].tolist()
            for (question, prompt), sampled in zip(batch, answers):
                tokens, eos = trim_response(sampled, self.eos_ids, self.tokenizer)
                text = decode_tokens(self.tokenizer, tokens)
                reward, parsed = verify(text, question["answer"])
                yield Response(
                    question["id"], prompt, tokens, reward, parsed, eos,
                    len(tokens) == self.max_tokens,
                )

    def logprobs(self, responses, *, entropy=False):
        ids, attention, position, targets, valid = pack_responses(
            responses, self.pad_id, self.device
        )
        # For S response tokens, the last S+1 logits start at the final prompt token.
        output = self.model(
            input_ids=ids,
            attention_mask=attention,
            position_ids=position,
            logits_to_keep=targets.shape[1] + 1,
            use_cache=False,
        )
        scores = output.logits[:, :-1][valid].float().div_(self.temperature)
        normalizer = scores.logsumexp(dim=-1)
        sampled = scores.gather(-1, targets[valid].unsqueeze(-1)).squeeze(-1) - normalizer
        uncertainty = normalizer - (scores.softmax(dim=-1) * scores).sum(dim=-1) if entropy else None
        return sampled, uncertainty

    @torch.no_grad()
    def score(self, responses, microbatch, *, entropy=False, anchor=None, base=False):
        self.model.eval()
        context = self.anchor(anchor, base=base) if base or anchor is not None else nullcontext()
        values, entropies = [], []
        with context:
            for start in range(0, len(responses), microbatch):
                logp, h = self.logprobs(responses[start:start + microbatch], entropy=entropy)
                values.append(logp.cpu())
                if h is not None:
                    entropies.append(h.cpu())
        return torch.cat(values), torch.cat(entropies) if entropies else None

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset_memory_stats(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_gib(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device) / 1024**3
        return None
