from collections.abc import Sequence
from importlib.metadata import version

import numpy as np
from PIL import Image

MODEL_ID = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"


class SigLIP:
    model_id = MODEL_ID
    revision = REVISION

    def __init__(self, processor, model):
        self.processor = processor
        self.model = model
        self.preprocessing = (
            f"hf-{version('transformers')}/torch-{version('torch')}/{model.dtype}/"
            f"{type(processor.image_processor).__name__}/text64-v1"
        )

    @classmethod
    def load(cls) -> "SigLIP":
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        source = snapshot_download(MODEL_ID, revision=REVISION)
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModel.from_pretrained(source, dtype=torch.float16)
        return cls(processor, model.to("cuda:0").eval())

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            batch = self.processor.image_processor(images=list(images), return_tensors="pt")
            inputs = batch.to(device=self.model.device, dtype=self.model.dtype)
            return self.model.get_image_features(**inputs).float().cpu().numpy()

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        with torch.inference_mode():
            tokens = self.processor.tokenizer(
                list(texts),
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            features = self.model.get_text_features(**tokens.to(self.model.device))
            return features.float().cpu().numpy()
