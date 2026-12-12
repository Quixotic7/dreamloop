"""Download the models Dreamloop needs into ./models (about 2 GB). Run once, by setup.sh."""
import os

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from diffusers import AutoencoderTiny, StableDiffusionPipeline

import engine

pipe = StableDiffusionPipeline.from_pretrained(
    engine.BASE_MODEL, torch_dtype=torch.float16, variant="fp16", safety_checker=None, cache_dir=engine.MODELS)
pipe.load_lora_weights(engine.LCM_LORA, weight_name="pytorch_lora_weights.safetensors", cache_dir=engine.MODELS)
AutoencoderTiny.from_pretrained(engine.TINY_VAE, cache_dir=engine.MODELS)
print("Models are in", engine.MODELS)
