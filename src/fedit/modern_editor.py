"""OPTIONAL modern 2D editing backbone for Free-Editor (not used in the paper).

The paper-faithful path is ``--editor sd15`` (Stable Diffusion v1.5 img2img via the
``stable_diffusion_mega`` community pipeline, see ``dataset_creation.py``). This module
adds ``--editor flux2-klein``: FLUX.2 [klein] 4B (Apache-2.0), an instruction/reference
image editor that runs in 4 sampling steps. See ``docs/BACKBONES.md`` for why it was
chosen and how it compares. Results obtained with it are a new variant of Free-Editor,
not the paper's results.

It needs a newer diffusers than the paper-faithful environment; see ``requirements-modern.txt``.
"""
from types import SimpleNamespace

import torch

MODERN_EDITORS = {
    "flux2-klein": "black-forest-labs/FLUX.2-klein-4B",
}


class Flux2KleinEditor:
    """Exposes the ``img2img(...)`` call used by ``edit_image_with_prompt`` in dataset_creation.py."""

    def __init__(self, model_id, device="cuda", dtype=torch.bfloat16, num_inference_steps=4, guidance_scale=1.0):
        from diffusers import Flux2KleinPipeline  # diffusers >= 0.37

        self.pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
        self.device = device
        self.steps = num_inference_steps
        self.guidance = guidance_scale

    @torch.no_grad()
    def img2img(self, prompt, image, strength=None, num_inference_steps=None, guidance_scale=None):
        # `strength`, `num_inference_steps` and `guidance_scale` are the SD v1.5 img2img settings
        # passed by dataset_creation.py; the step-distilled klein model uses its own defaults.
        w, h = image.size
        w16, h16 = max(16, (w // 16) * 16), max(16, (h // 16) * 16)
        out = self.pipe(
            image=[image.convert("RGB")],
            prompt=f"Edit this image so that it shows: {prompt}. Keep the object's shape, pose, the camera viewpoint and the background unchanged.",
            height=h16,
            width=w16,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance,
            generator=torch.Generator(device="cpu").manual_seed(int(torch.randint(1 << 31, ()).item())),
        ).images[0]
        if out.size != (w, h):
            out = out.resize((w, h))
        return SimpleNamespace(images=[out])


def initialize_modern_editor(name, device="cuda"):
    if name not in MODERN_EDITORS:
        raise ValueError(f"unknown modern editor '{name}', choose from {list(MODERN_EDITORS)}")
    return Flux2KleinEditor(MODERN_EDITORS[name], device=device)
