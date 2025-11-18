import torch
from diffusers import StableDiffusionPipeline

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # БЕСПЛАТНЫЙ teacher — Stable Diffusion 1.5
    model_id = "runwayml/stable-diffusion-v1-5"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        # ВАЖНО: без revision="fp16"
    )

    pipe = pipe.to(device)

    # Бережём память на 3050
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xFormers enabled")
    except Exception as e:
        print("xFormers not enabled:", e)

    pipe.enable_attention_slicing("max")

    prompt = "a cat in cyberpunk city, highly detailed, 4k"
    image = pipe(
        prompt,
        num_inference_steps=20,
        guidance_scale=7.5
    ).images[0]

    out_path = "test_output.png"
    image.save(out_path)
    print(f"Saved image to {out_path}")

if __name__ == "__main__":
    main()
