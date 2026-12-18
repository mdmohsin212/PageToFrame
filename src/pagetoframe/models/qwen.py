import hashlib
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
ADAPTER_SHA256 = {
    "adapter_config.json": "970013cff361f6fd5923d28b2bf8dd8a72ca7a2f02d95641542ade532cda6460",
    "adapter_model.safetensors": "ddb92e8c6732bccbc6b6921f9d16c9d3162a3ea414fed23b8de3d33db1ec4cfa",
}
MAX_TOKENS = 64


def verify_adapter(directory: Path) -> None:
    for name, expected in ADAPTER_SHA256.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"M3_1000 checksum mismatch for {name}")


def _allowed(tokenizer, choices: Sequence[str], eos: int, offset: int, *, integer_prefix=None):
    prefixes = defaultdict(set)
    for text in choices:
        tokens = tokenizer.encode(text, add_special_tokens=False) + [eos]
        if len(tokens) > MAX_TOKENS:
            raise ValueError("QA output exceeds the token budget")
        for i, token in enumerate(tokens):
            prefixes[tuple(tokens[:i])].add(token)
    allowed = {key: sorted(values) for key, values in prefixes.items()}
    if integer_prefix is not None:
        start = tuple(tokenizer.encode(integer_prefix, add_special_tokens=False))
        encoded = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        if any(len(tokens) != 1 for tokens in encoded):
            raise ValueError("count decoding requires single-token digits")
        digits = {tokens[0] for tokens in encoded}
        zero = encoded[0][0]
        if len(digits) != 10 or not digits <= prefixes.get(start, set()):
            raise ValueError("incompatible count prefix or tokenizer")

    def next_tokens(batch_id, ids):
        key = tuple(ids[offset:].tolist())
        if integer_prefix is not None and key[: len(start)] == start:
            pos = len(start)
            if len(key) > pos and key[pos] in digits and key[pos] != zero:
                end = pos + 1
                while end < len(key) and key[end] in digits:
                    end += 1
                key = key[: pos + 1] + key[end:]
                if len(key) == pos + 1:
                    return sorted(digits.union(allowed[key]))
        return allowed[key]

    return next_tokens


class Qwen:
    def __init__(self, processor, model, *, has_adapter: bool = False):
        self.processor = processor
        self.model = model
        self.has_adapter = has_adapter
        self._lock = Lock()

    @classmethod
    def load(cls, adapter: Path | None = None) -> "Qwen":
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        from huggingface_hub import snapshot_download

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen NF4 requires a CUDA GPU")
        if adapter is not None:
            verify_adapter(adapter)
        
        source = snapshot_download(MODEL_ID, revision=REVISION)
        processor = AutoProcessor.from_pretrained(source)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            source,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            ),
        )
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("expected a 4-bit Qwen checkpoint")
        
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
            lora = [name for name, _ in model.named_parameters() if ".lora_" in name]
            if len(lora) != 392 or any(".language_model.layers." not in name for name in lora):
                raise RuntimeError("unexpected M3 adapter layout")
            
        return cls(processor, model.eval(), has_adapter=adapter is not None)

    def __call__(self, content: list[dict]) -> str:
        return self._generate(content, (), False)

    def answer(
        self,
        content: list[dict],
        choices: Sequence[str],
        *,
        adapted: bool,
        integer_prefix: str | None = None,
    ) -> str:
        if not choices:
            raise ValueError("missing QA choices")
        if adapted and not self.has_adapter:
            raise ValueError("M3 requires the trained adapter")
        return self._generate(content, choices, adapted, integer_prefix=integer_prefix)

    def _generate(
        self,
        content: list[dict],
        choices: Sequence[str],
        adapted: bool,
        *,
        integer_prefix: str | None = None,
    ) -> str:
        import torch

        with self._lock, torch.inference_mode():
            mode = (
                self.model.disable_adapter() if self.has_adapter and not adapted else nullcontext()
            )
            with mode:
                x = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(self.model.device)
                n = x.input_ids.shape[1]
                kwargs = {}
                if choices:
                    eos = self.model.generation_config.eos_token_id
                    if isinstance(eos, (list, tuple)):
                        eos = eos[0]
                    kwargs["prefix_allowed_tokens_fn"] = _allowed(
                        self.processor.tokenizer, choices, eos, n, integer_prefix=integer_prefix
                    )
                tokens = self.model.generate(
                    **x, do_sample=False, max_new_tokens=MAX_TOKENS, **kwargs
                )
                return self.processor.tokenizer.decode(
                    tokens[0, n:], skip_special_tokens=True
                ).strip()
