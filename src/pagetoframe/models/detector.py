from collections.abc import Mapping
from math import isfinite

from PIL import Image

from pagetoframe.verification.evidence import Detection

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
BOX_THRESHOLD = 0.4
TEXT_THRESHOLD = 0.3
_PHRASES = {"cap": "a baseball cap", "bucket": "a plastic bucket", "mug": "a coffee mug"}


def _best(subject, time_s, size, hit) -> Detection | None:
    if not len(hit["scores"]):
        return None
    i = hit["scores"].argmax().item()
    score = hit["scores"][i].item()
    coords = hit["boxes"][i].tolist()
    if not all(isfinite(x) for x in [score, *coords]):
        raise ValueError("non-finite detector output")
    left, top, right, bottom = (round(x) for x in coords)
    left, top = max(0, left), max(0, top)
    right, bottom = min(size[0], right), min(size[1], bottom)
    if left >= right or top >= bottom:
        return None
    return Detection(subject, time_s, score, (left, top, right, bottom))


class GroundingDino:
    def __init__(self, processor, model, *, batch_size: int = 2):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("invalid detector batch size")
        self.processor = processor
        self.model = model
        self.batch_size = batch_size

    @classmethod
    def load(cls, batch_size: int = 2) -> "GroundingDino":
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        source = snapshot_download(MODEL_ID, revision=REVISION)
        processor = AutoProcessor.from_pretrained(source)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(source)
        return cls(processor, model.to("cuda:0").eval(), batch_size=batch_size)

    def __call__(self, subject: str, frames: Mapping[float, Image.Image]) -> list[Detection]:
        import torch

        phrase = _PHRASES.get(subject, f"a {subject}")
        times = sorted(frames)
        detections = []
        with torch.inference_mode():
            for start in range(0, len(times), self.batch_size):
                group = times[start : start + self.batch_size]
                images = [frames[t] for t in group]
                x = self.processor(
                    images=images, text=[[phrase] for _ in group], return_tensors="pt"
                )
                x = x.to(self.model.device)
                results = self.processor.post_process_grounded_object_detection(
                    self.model(**x),
                    x.input_ids,
                    threshold=BOX_THRESHOLD,
                    text_threshold=TEXT_THRESHOLD,
                    target_sizes=[(im.height, im.width) for im in images],
                )
                for t, hit in zip(group, results, strict=True):
                    best = _best(subject, t, frames[t].size, hit)
                    if best is not None:
                        detections.append(best)
        return detections
