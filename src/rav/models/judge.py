"""Run a vision-language judge on one chest X-ray + chat messages, on either backend.

    judge = load_judge("qwen3vl-32b")          # short name from configs/models.yaml, a repo id, or a local path
    out = judge.run(image_path, messages)      # messages from rav.prompts.build_messages
    out.text                                   # raw model output (JSON expected)

Backends:
    "mlx" - mlx-vlm on Apple Silicon (4-bit MLX weights). For local debugging.
    "hf"  - Hugging Face transformers on CUDA (BF16 weights). For the cluster.
    "auto" - "mlx" on an Apple Silicon Mac with mlx-vlm installed, else "hf".
"""
from __future__ import annotations

import importlib.util
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from rav.models.registry import resolve_model_path

# Default cap on the longest image side, in pixels. Chest X-rays are often 3000 px or more, which a
# Qwen-VL processor turns into thousands of image tokens. Capping keeps memory and speed predictable
# and makes the input identical on both backends. Set to None to pass images at full size.
DEFAULT_MAX_IMAGE_SIDE = 1536

# Architectures that need custom code (trust_remote_code) and a dedicated adapter, not the generic path.
_CUSTOM_ARCHITECTURES = {"CheXagentForConditionalGeneration", "Maira2ForConditionalGeneration"}


@dataclass
class JudgeOutput:
    text: str
    prompt_tokens: int
    generation_tokens: int
    seconds: float
    hit_max_tokens: bool


def default_backend() -> str:
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    return "mlx" if is_apple_silicon and importlib.util.find_spec("mlx_vlm") else "hf"


def prepare_image(image: str | Path | Image.Image, max_side: int | None = DEFAULT_MAX_IMAGE_SIDE) -> Image.Image:
    """Load as RGB and shrink so the longest side is at most max_side (aspect ratio kept)."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


class MLXJudge:
    backend = "mlx"

    def __init__(self, model_path: str, adapter_path: str | None = None,
                 max_image_side: int | None = DEFAULT_MAX_IMAGE_SIDE):
        from mlx_vlm import load

        self.model_path, self.adapter_path, self.max_image_side = model_path, adapter_path, max_image_side
        self.model, self.processor = load(model_path, adapter_path=adapter_path)

    def run(self, image, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.0) -> JudgeOutput:
        from mlx_vlm import apply_chat_template, generate

        prompt = apply_chat_template(self.processor, self.model.config, messages, num_images=1)
        t0 = time.time()
        result = generate(
            self.model, self.processor, prompt,
            image=[prepare_image(image, self.max_image_side)],
            max_tokens=max_tokens, temperature=temperature, verbose=False,
        )
        return JudgeOutput(
            text=result.text,
            prompt_tokens=result.prompt_tokens,
            generation_tokens=result.generation_tokens,
            seconds=time.time() - t0,
            hit_max_tokens=result.generation_tokens >= max_tokens,
        )


class HFJudge:
    backend = "hf"

    def __init__(self, model_path: str, adapter_path: str | None = None,
                 max_image_side: int | None = DEFAULT_MAX_IMAGE_SIDE, device_map: str = "auto"):
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.model_path, self.adapter_path, self.max_image_side = model_path, adapter_path, max_image_side

        architectures = set(AutoConfig.from_pretrained(model_path).architectures or [])
        if architectures & _CUSTOM_ARCHITECTURES:
            raise NotImplementedError(
                f"{model_path} uses custom model code ({', '.join(architectures)}); "
                "it needs a dedicated judge adapter, not the generic transformers path."
            )

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map=device_map
        )
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def run(self, image, messages: list[dict], max_tokens: int = 4096, temperature: float = 0.0) -> JudgeOutput:
        import torch

        hf_messages = _to_hf_messages(messages, prepare_image(image, self.max_image_side))
        inputs = self.processor.apply_chat_template(
            hf_messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, **sampling)
        new_tokens = out[0, prompt_len:]
        text = self.processor.decode(new_tokens, skip_special_tokens=True)
        return JudgeOutput(
            text=text,
            prompt_tokens=prompt_len,
            generation_tokens=len(new_tokens),
            seconds=time.time() - t0,
            hit_max_tokens=len(new_tokens) >= max_tokens,
        )


def _to_hf_messages(messages: list[dict], image: Image.Image) -> list[dict]:
    """Convert {"role", "content": str} messages to transformers' content-block format.

    The image goes first in the last user message, matching mlx-vlm's placement.
    """
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    converted = []
    for i, m in enumerate(messages):
        blocks = [{"type": "text", "text": m["content"]}]
        if i == last_user:
            blocks.insert(0, {"type": "image", "image": image})
        converted.append({"role": m["role"], "content": blocks})
    return converted


def load_judge(model: str, backend: str = "auto", adapter_path: str | None = None,
               max_image_side: int | None = DEFAULT_MAX_IMAGE_SIDE):
    """Load a judge. `model` is a short name from configs/models.yaml, a repo id, or a local path."""
    if backend == "auto":
        backend = default_backend()
    if backend not in ("mlx", "hf"):
        raise ValueError(f"Unknown backend {backend!r}; use 'mlx', 'hf' or 'auto'.")
    model_path = resolve_model_path(model, backend)
    cls = MLXJudge if backend == "mlx" else HFJudge
    return cls(model_path, adapter_path=adapter_path, max_image_side=max_image_side)
