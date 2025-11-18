import argparse
from pathlib import Path

import torch
from PIL import Image
from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import TeacherConfig, StableDiffusionTeacher


def build_tiny_student_for_consistency(teacher_unet, device, tiny_channels=(128, 256, 512)):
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
    p = argparse.ArgumentParser(description="Compare teacher vs last-step tiny student")
    p.add_argument("--checkpoint", type=str, required=True, help="student_tiny_consistency_final.pt")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=10, help="Total DDIM steps")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--out", type=str, default="outputs_last_step")
    return p.parse_args()


def main():
    args = parse_args()

    # 1) Teacher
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
    unet = teacher.unet

    # 2) Student из чекпоинта consistency-тренинга
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg_dict = ckpt.get("config", {})
    tiny_channels = cfg_dict.get("tiny_channels", (128, 256, 512))

    student = build_tiny_student_for_consistency(unet, device, tiny_channels=tiny_channels)
    student.load_state_dict(ckpt["student_state_dict"])
    student.eval()

    # 3) Текстовые эмбеддинги (cond + uncond для CFG teacher'а)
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
        text_embeds = enc_out.last_hidden_state  # cond

    uncond_inputs = tokenizer(
        [""],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    uncond_ids = uncond_inputs.input_ids.to(device)
    uncond_mask = uncond_inputs.attention_mask.to(device)

    with torch.no_grad():
        uncond_out = text_encoder(
            input_ids=uncond_ids,
            attention_mask=uncond_mask,
        )
        uncond_embeds = uncond_out.last_hidden_state  # uncond

    text_embeds_cat = torch.cat([uncond_embeds, text_embeds], dim=0)

    # 4) DDIM расписание
    scheduler.set_timesteps(args.steps, device=device)
    timesteps = scheduler.timesteps

    height, width = args.height, args.width
    latent_h, latent_w = height // 8, width // 8

    generator = torch.Generator(device=device).manual_seed(args.seed)

    # начинаем с одного и того же шума для обоих вариантов
    latents0 = torch.randn(
        1, 4, latent_h, latent_w,
        generator=generator,
        device=device,
        dtype=next(unet.parameters()).dtype,
    )

    # ---- Вариант 1: чистый teacher (для сравнения) ----
    latents_teacher = latents0.clone()

    with torch.no_grad():
        for t in timesteps:
            latents_in = torch.cat([latents_teacher] * 2, dim=0)
            noise_pred = unet(
                latents_in,
                t,
                encoder_hidden_states=text_embeds_cat,
            ).sample
            noise_uncond, noise_text = noise_pred.chunk(2, dim=0)
            noise_cfg = noise_uncond + 7.5 * (noise_text - noise_uncond)

            step_res = scheduler.step(noise_cfg, t, latents_teacher)
            latents_teacher = step_res.prev_sample

    imgs_teacher = latents_to_pil(vae, latents_teacher)

    # ---- Вариант 2: teacher первые (steps-1) шагов, student — последний ----
    latents_mix = latents0.clone()

    with torch.no_grad():
        # первые steps-1 шагов — teacher
        for t in timesteps[:-1]:
            latents_in = torch.cat([latents_mix] * 2, dim=0)
            noise_pred = unet(
                latents_in,
                t,
                encoder_hidden_states=text_embeds_cat,
            ).sample
            noise_uncond, noise_text = noise_pred.chunk(2, dim=0)
            noise_cfg = noise_uncond + 7.5 * (noise_text - noise_uncond)

            step_res = scheduler.step(noise_cfg, t, latents_mix)
            latents_mix = step_res.prev_sample

        # последний шаг — student (без CFG, он учился уже на noise_cfg)
        t_last = timesteps[-1]
        latents_student_in = latents_mix.to(dtype=torch.float32)
        text_embeds_student = text_embeds.to(dtype=torch.float32)

        noise_student = student(
            latents_student_in,
            t_last,
            encoder_hidden_states=text_embeds_student,
        ).sample  # eps_student ≈ noise_cfg_teacher

        step_res_last = scheduler.step(
            noise_student.to(latents_mix.dtype),
            t_last,
            latents_mix,
        )
        latents_mix = step_res_last.prev_sample

    imgs_mix = latents_to_pil(vae, latents_mix)

    # 5) Сохраняем обе картинки рядом
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs_teacher[0].save(out_dir / "teacher_full.png")
    imgs_mix[0].save(out_dir / "teacher_9_steps_student_last.png")

    print(f"[LastStep] Saved teacher_full.png and teacher_9_steps_student_last.png to {out_dir}")


if __name__ == "__main__":
    main()
