import os
import torch
from diffusers import ZImagePipeline


def create_pipeline() -> ZImagePipeline:
    """
    Load the model into a pipline object and return it.

    Returns
    -------
    ZImagePipeline
        Model object.
    """
    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
    )
    pipe.to("cuda")
    return pipe


def create_image(
    pipe: ZImagePipeline,
    prompt: str,
    output_path: str,
    steps: int = 9,
    width: int = 1024,
    height: int = 1024,
    cfg: float = 0.0,
    seed=None,
):
    """
    Create an image.

    Parameters
    ----------
    pipe : ZImagePipeline
        Pipeline object created from 'create_pipeline()'.
    prompt : str
        Prompt for the image.
    output_path : str
        Path to save the image to.
    steps : int, optional
        Number of steps to use on the image, by default 9
    width : int, optional
        Width of the image, by default 1024
    height : int, optional
        Height of the image, by default 1024
    cfg : float, optional
        Guidance scale to guide the prompt, by default 0.0, NOTE: Not needed for turbo models.
    seed : _type_, optional
        Seed used for image generation, if None, one will be generated for you, by default None
    """
    if seed is None:
        seed = torch.Generator("cuda").manual_seed(42)

    image = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=steps,  # This actually results in 8 DiT forwards
        guidance_scale=cfg,  # Guidance should be 0 for the Turbo models
        generator=seed,
    ).images[0]

    image.save(output_path)


def load_prompts(prompt_file: str) -> list:
    with open(prompt_file, "r", encoding="utf-8") as file:
        return file.read().split("\n")


if __name__ == "__main__":

    pipe = create_pipeline()
    prompts = load_prompts("prompts.txt")

    index = 0
    prefix = "example"
    image_dir = "output"
    os.makedirs(image_dir, exist_ok=True)
    for p in prompts:
        file_name = f"{prefix}_{index}.png"
        output_path = os.path.join(image_dir, file_name)
        create_image(pipe, p, output_path)
        index += 1
