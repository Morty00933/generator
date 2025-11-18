import argparse
from pathlib import Path

import torch
from PIL import Image
from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import StableDiffusionTeacher, TeacherConfig


def build_tiny_student_from_config(teacher_unet, device, tiny_channels=(128, 256, 512)):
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

    try:
        student_unet.enable_gradient_checkpointing()
    except Exception:
        pass

    return student_unet


def load_student(checkpoint_path: str, teacher_unet, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg_dict = ckpt.get("config", {})
    tiny_channels = cfg_dict.get("tiny_channels", (128, 256, 512))

    student = build_tiny_student_from_config(teacher_unet, device, tiny_channels=tiny_channels)
    state_dict = ckpt["student_state_dict"]
    student.load_state_dict(state_dict, strict=True)
    student.eval()
    return student


def latents_to_pil(vae, latents: torch.Tensor):
    # приводим латенты к типу и устройству VAE
    vae_param = next(vae.parameters())
    vae_dtype = vae_param.dtype
    vae_device = vae_param.device

    latents = latents.to(device=vae_device, dtype=vae_dtype)

    # стандартный scaling для SD 1.5
    latents = latents / 0.18215

    with torch.no_grad():
        images = vae.decode(latents).sample

    images = (images / 2 + 0.5).clamp(0, 1)  # [-1,1] -> [0,1]
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()

    pil_images = []
    for img in images:
        pil_images.append(Image.fromarray((img * 255).astype("uint8")))
    return pil_images


def parse_args():
    p = argparse.ArgumentParser(description="Generate image with tiny student (1-step)")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to student checkpoint (.pt)")
    p.add_argument("--prompt", type=str, required=True, help="Text prompt")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--height", type=int, default=384, help="Image height")
    p.add_argument("--width", type=int, default=384, help="Image width")
    p.add_argument("--out", type=str, default="outputs_student_tiny", help="Output directory")
    return p.parse_args()


def main():
    args = parse_args()

    # 1) teacher: берём VAE, tokenizer, text_encoder, scheduler
    t_cfg = TeacherConfig(
        height=args.height,
        width=args.width,
        num_inference_steps=20,  # teacher нам здесь только для компонентов
    )
    teacher = StableDiffusionTeacher(t_cfg)
    device = teacher.device

    # 2) tiny-student из чекпоинта
    student = load_student(args.checkpoint, teacher.unet, device)
    print("[Student] Loaded tiny student from checkpoint:", args.checkpoint)

    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder
    scheduler = teacher.scheduler
    vae = teacher.vae

    # 3) текст → эмбеддинги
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
        text_embeds = enc_out.last_hidden_state  # [1, seq_len, hidden]

    text_embeds_student = text_embeds.to(dtype=torch.float32)

    # 4) инициализация латентов и шага диффузии
    height, width = args.height, args.width
    latent_h, latent_w = height // 8, width // 8

    generator = torch.Generator(device=device).manual_seed(args.seed)

    latents = torch.randn(
        1, 4, latent_h, latent_w,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    # Задаём расписание с 1 шагом
    scheduler.set_timesteps(1, device=device)
    t = scheduler.timesteps[0]

    print(f"[Student] One-step generation at timestep {t} (num_inference_steps=1)")

    with torch.no_grad():
        noise_pred = student(
            latents,
            t,
            encoder_hidden_states=text_embeds_student,
        ).sample

        # один шаг обновления через scheduler
        step_output = scheduler.step(noise_pred, t, latents)
        latents_denoised = step_output.prev_sample

    # 5) декодируем через VAE teacher’а
    pil_images = latents_to_pil(vae, latents_denoised)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "student_tiny_1step.png"
    pil_images[0].save(out_path)
    print(f"[Student] Saved image to {out_path}")


if __name__ == "__main__":
    main()
