from diffusers import DiffusionPipeline
import torch
import os
from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel,FlowMatchEulerDiscreteScheduler
from peft import PeftModel

from diffusers import StableDiffusion3Pipeline, SD3Transformer2DModel, FlowMatchEulerDiscreteScheduler

os.environ["HF_TOKEN"] = "XXXX"

transformer = SD3Transformer2DModel.from_pretrained(
    "stabilityai/stable-diffusion-3-medium-diffusers",
    subfolder="transformer",
    torch_dtype=torch.float16,
)
transformer = PeftModel.from_pretrained(transformer, "jasperai/flash-sd3")



def generate_image(text: str):
    """Generate image based on description of the story and return PIL image"""
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        transformer=transformer,
        torch_dtype=torch.float16,
        text_encoder_3=None,
        tokenizer_3=None,
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    
    image = pipe(text, num_inference_steps=10, guidance_scale=7.5).images[0]
    return image   # ✅ return image object instead of saving

