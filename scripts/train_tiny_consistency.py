import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, List

import torch
import torch.nn.functional as F
from torch import optim
from PIL import Image

from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import TeacherConfig, StableDiffusionTeacher


# =========================
#   CONFIG
# =========================

@dataclass
class ConsistencyConfig:
    height: int = 384
    width: int = 384

    guidance_scale: float = 7.5
    num_teacher_steps: int = 10          # сколько шагов у teacher в расписании
    lr: float = 5e-5
    batch_size: int = 1
    max_steps: int = 500                 # общее число train-шагов

    tiny_channels: Sequence[int] = (192, 384, 768)

    sample_every: int = 50               # каждые N шагов сохранять картинку
    sample_prompt: str = "a cute cat, digital art"
    sample_seed: int = 123

    out_dir: str = "models_consistency"
    samples_dir: str = "samples_consistency"


# =========================
#   ВСПОМОГАТЕЛЬНЫЕ ШТУКИ
# =========================

def build_tiny_student(teacher_unet, device, tiny_channels: Sequence[int]):
    teacher_cfg = teacher_unet.config
    cross_attention_dim = teacher_cfg.cross_attention_dim
    attention_head_dim = teacher_cfg.attention_head_dim

    block_out_channels = tuple(tiny_channels)

    student_cfg = dict(
        sample_size=48,
        in_channels=4,
        out_channels=4,
        layers_per_block=2,
        block_out_channels=block_out_channels,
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
        print("[Consistency] Enabled gradient checkpointing for student")
    except Exception as e:
        print("[Consistency] Could not enable gradient checkpointing:", e)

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


@torch.no_grad()
def sample_with_student(
    cfg: ConsistencyConfig,
    teacher: StableDiffusionTeacher,
    student: UNet2DConditionModel,
    step: int,
):
    device = teacher.device
    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder
    scheduler = teacher.scheduler
    vae = teacher.vae

    prompts = [cfg.sample_prompt]

    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)

    enc_out = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )
    text_embeds = enc_out.last_hidden_state.to(dtype=torch.float32)

    height, width = cfg.height, cfg.width
    latent_h, latent_w = height // 8, width // 8

    generator = torch.Generator(device=device).manual_seed(cfg.sample_seed)

    latents = torch.randn(
        1, 4, latent_h, latent_w,
        generator=generator,
        device=device,
        dtype=torch.float32,
    )

    scheduler.set_timesteps(1, device=device)
    t = scheduler.timesteps[0]

    student.eval()
    noise_pred = student(
        latents,
        t,
        encoder_hidden_states=text_embeds,
    ).sample

    step_out = scheduler.step(noise_pred.to(latents.dtype), t, latents)
    latents_denoised = step_out.prev_sample

    pil_images = latents_to_pil(vae, latents_denoised)

    out_dir = Path(cfg.samples_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"step_{step:06d}.png"
    pil_images[0].save(out_path)
    print(f"[Sample] Saved student sample at step {step} to {out_path}")


# =========================
#   TRAIN LOOP
# =========================

def train_consistency(cfg: ConsistencyConfig, prompts: List[str]):
    # ----- Teacher -----
    t_cfg = TeacherConfig(
        height=cfg.height,
        width=cfg.width,
        num_inference_steps=cfg.num_teacher_steps,
    )
    teacher = StableDiffusionTeacher(t_cfg)
    device = teacher.device

    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder
    scheduler = teacher.scheduler

    # ----- Student -----
    student = build_tiny_student(teacher.unet, device, cfg.tiny_channels)
    optimizer = optim.AdamW(student.parameters(), lr=cfg.lr)

    scheduler.set_timesteps(cfg.num_teacher_steps, device=device)
    timesteps = scheduler.timesteps

    print(f"[Consistency] Timesteps len={len(timesteps)}")
    print(f"[Consistency] Starting training for {cfg.max_steps} steps")

    step = 0
    prompt_idx = 0

    while step < cfg.max_steps:
        batch_prompts = []
        for _ in range(cfg.batch_size):
            batch_prompts.append(prompts[prompt_idx % len(prompts)])
            prompt_idx += 1

        step += 1

        # ---- text embeds / uncond embeds (CFG) ----
        text_inputs = tokenizer(
            batch_prompts,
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
            text_embeds = enc_out.last_hidden_state

        uncond_inputs = tokenizer(
            [""] * len(batch_prompts),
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
            uncond_embeds = uncond_out.last_hidden_state

        text_embeds_cat = torch.cat([uncond_embeds, text_embeds], dim=0)

        # ---- выбираем t1 -> t2 ----
        num_t = timesteps.shape[0]  # реальное число шагов в расписании
        i = torch.randint(0, num_t - 1, (1,), device=device).item()
        t1 = timesteps[i]
        t2 = timesteps[i + 1]

        # ---- init noise at t0 ----
        height, width = cfg.height, cfg.width
        latent_h, latent_w = height // 8, width // 8
        bsz = len(batch_prompts)

        teacher_dtype = next(teacher.unet.parameters()).dtype

        latents = torch.randn(
            bsz, 4, latent_h, latent_w,
            device=device,
            dtype=teacher_dtype,
        )

        # ---- teacher multi-step до t1 + CFG noise на t1 ----
        with torch.no_grad():
            for j in range(0, i):
                t = timesteps[j]
                latents_in = torch.cat([latents] * 2, dim=0)
                noise_pred = teacher.unet(
                    latents_in,
                    t,
                    encoder_hidden_states=text_embeds_cat,
                ).sample
                noise_uncond, noise_text = noise_pred.chunk(2, dim=0)
                noise_cfg = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)

                step_res = scheduler.step(noise_cfg, t, latents)
                latents = step_res.prev_sample

            latents_t1 = latents.clone()

            latents_in = torch.cat([latents_t1] * 2, dim=0)
            noise_pred_t1 = teacher.unet(
                latents_in,
                t1,
                encoder_hidden_states=text_embeds_cat,
            ).sample
            noise_uncond_t1, noise_text_t1 = noise_pred_t1.chunk(2, dim=0)
            noise_cfg_t1 = noise_uncond_t1 + cfg.guidance_scale * (noise_text_t1 - noise_uncond_t1)
            # это таргет eps_teacher

        # ---- student: учим предсказывать noise_cfg_t1 ----
        student.train()
        optimizer.zero_grad(set_to_none=True)

        latents_t1_student = latents_t1.to(dtype=torch.float32)
        text_embeds_student = text_embeds.to(dtype=torch.float32)

        noise_student = student(
            latents_t1_student,
            t1,
            encoder_hidden_states=text_embeds_student,
        ).sample  # eps_student

        teacher_eps_target = noise_cfg_t1.to(dtype=torch.float32)

        loss = F.mse_loss(noise_student, teacher_eps_target)

        if not torch.isfinite(loss):
            print(f"[Consistency] Non-finite loss at step {step}: {loss.item()}")
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()

        print(
            f"[Consistency] Step {step}/{cfg.max_steps}, "
            f"t1_idx={i}, t1={int(t1)}, t2={int(t2)}, loss={loss.item():.6f}"
        )

        if step % 500 == 0:
            out_dir = Path(cfg.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = out_dir / f"student_tiny_consistency_step{step}.pt"
            torch.save(
                {
                    "student_state_dict": student.state_dict(),
                    "config": cfg.__dict__,
                    "step": step,
                },
                ckpt_path,
            )
            print(f"[Consistency] Saved checkpoint at step {step} to {ckpt_path}")

        if step % cfg.sample_every == 0:
            sample_with_student(cfg, teacher, student, step)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "student_tiny_consistency_final.pt"
    torch.save(
        {
            "student_state_dict": student.state_dict(),
            "config": cfg.__dict__,
        },
        ckpt_path,
    )
    print(f"[Consistency] Training finished. Saved final checkpoint to {ckpt_path}")


# =========================
#   CLI
# =========================

def parse_args():
    p = argparse.ArgumentParser(description="Tiny-student consistency-style distillation trainer")
    p.add_argument("--steps", type=int, default=500, help="Total training steps")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--teacher-steps", type=int, default=10)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--sample-every", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = ConsistencyConfig(
        height=args.height,
        width=args.width,
        lr=args.lr,
        num_teacher_steps=args.teacher_steps,
        max_steps=args.steps,
        sample_every=args.sample_every,
    )

    prompts = [
        "a cute cat, digital art",
        "a futuristic city with flying cars, cinematic, 4k",
        "a dragon flying over a medieval castle, concept art",
        "beautiful landscape with mountains and lake, sunrise, 4k",
        "a portrait of a medieval knight, hyperrealistic",
        "a cozy living room with a fireplace, 3d render",
    ]

    train_consistency(cfg, prompts)


if __name__ == "__main__":
    main()
