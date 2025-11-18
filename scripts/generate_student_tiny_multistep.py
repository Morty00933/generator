import argparse
from pathlib import Path

import torch
from PIL import Image
from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import TeacherConfig, StableDiffusionTeacher


def build_tiny_student(teacher_unet, device, tiny_channels=(128, 256, 512)):
    teacher_cfg = teacher_unet.config
    cross_attention_dim = teacher_cfg.cross_attention_dim
    attention_head_dim = teacher_cfg.attention_head_dim

    student_cfg = dict(
        sample_size=48,
        in_channels=4,
        out_channels=4,
        layers_per_block=2,
        block_out_channels=tuple(tiny_channels),
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
        ),
        up_block_types=(
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        cross_attention_dim=cross_attention_dim,
        attention_head_dim=attention_head_dim,
    )

    student_unet = UNet2DConditionModel(**student_cfg)
    student_unet = student_unet.to(device=device, dtype=torch.float32)
    return student_unet


def latents_to_pil(vae, latents: torch.Tensor):
    vae_param = next(vae.parameters())
    vae_dtype = vae_param.dtype
    vae_device = vae_param.device

    latents = latents.to(device=vae_device, dtype=vae_dtype)
    latents = latents / 0.18215

    with torch.no_grad():
        images = vae.decode(latents).sample

    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()

    pil_images = []
    for img in images:
        pil_images.append(Image.fromarray((img * 255).astype("uint8")))
    return pil_images


def parse_args():
    p = argparse.ArgumentParser(description="Tiny student multi-step sampler")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="models_consistency/student_tiny_consistency_final.pt")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=10, help="number of DDIM steps with student")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--out", type=str, default="outputs_student_multistep")
    return p.parse_args()


def main():
    args = parse_args()

    # 1) Поднимаем teacher только ради текстового энкодера, VAE и scheduler
    t_cfg = TeacherConfig(
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
    )
    teacher = StableDiffusionTeacher(t_cfg)
    device = teacher.device

    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder
    scheduler = teacher.scheduler
    vae = teacher.vae
    teacher_unet = teacher.unet

    # 2) Загружаем студента из consistency-чекпоинта
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg_dict = ckpt.get("config", {})
    tiny_channels = cfg_dict.get("tiny_channels", (128, 256, 512))

    student = build_tiny_student(teacher_unet, device, tiny_channels=tiny_channels)
    student.load_state_dict(ckpt["student_state_dict"])
    student.eval()

    # 3) Текст → эмбеддинги
    prompts = [args.prompt]

    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)

    with torch.no_grad():
        enc_out = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        text_embeds = enc_out.last_hidden_state.to(dtype=torch.float32)

    # 4) DDIM-расписание, полностью student-only
    scheduler.set_timesteps(args.steps, device=device)
    timesteps = scheduler.timesteps

    height, width = args.height, args.width
    latent_h, latent_w = height // 8, width // 8

    generator = torch.Generator(device=device).manual_seed(args.seed)

    latents = torch.randn(
        1, 4, latent_h, latent_w,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    with torch.no_grad():
        for t in timesteps:
            noise_pred = student(
                latents,
                t,
                encoder_hidden_states=text_embeds,
            ).sample

            step_res = scheduler.step(noise_pred.to(latents.dtype), t, latents)
            latents = step_res.prev_sample

    pil_images = latents_to_pil(vae, latents)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"student_multistep_{args.steps}steps.png"
    pil_images[0].save(out_path)
    print(f"[StudentMulti] Saved image to {out_path}")


if __name__ == "__main__":
    main()
