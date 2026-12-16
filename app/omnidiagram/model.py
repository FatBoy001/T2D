import logging
logger = logging.getLogger(__name__)

import gc
import torch
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
from app.omnidiagram.config import OmniDiagramConfig
from PIL import Image


class OmniDiagram:
    def __init__(self, config: OmniDiagramConfig):
        self.config = config
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return

        logger.info("Loading model...")

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id
        )

        self.model = (
            Qwen2_5_VLForConditionalGeneration
            .from_pretrained(
                self.config.model_id,
                torch_dtype=self.config.dtype,
                attn_implementation=(
                    self.config.attn_implementation
                ),
                low_cpu_mem_usage=True,
            )
            .to(self.config.device)
            .eval()
        )

        logger.info("Model loaded.")

    def generate(self, prompt, image_path=None, max_new_tokens=2048, *, streamer=None):
        content = [{"type": "text", "text": prompt}]
        images = None

        if image_path is not None:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            images = [image]
            content.insert(0, {"type": "image", "image": image})

        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(self.config.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                streamer=streamer,
            )

        generated_ids = outputs[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0]

    def close(self):
        self.model = None
        self.processor = None

        gc.collect()

        if self.config.device.startswith("xpu"):
            torch.xpu.empty_cache()

        elif self.config.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
