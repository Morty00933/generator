from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset

from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import StableDiffusionTeacher, TeacherConfig


@dataclass
class DistillConfig:
    height: int = 384
    width: int = 384
    lr: float = 5e-5
    max_steps: int = 100          # общее число шагов
    batch_size: int = 1
    save_every: int = 50          # как часто сохранять чекпоинт
    out_dir: str = "models"       # куда сохранять веса
    tiny_channels: Sequence[int] = (128, 256, 512)


class PromptDataset(Dataset):
    """Простейший датасет: просто список промптов."""

    def __init__(self, prompts: List[str]):
        self.prompts = prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx: int):
        return self.prompts[idx]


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
        print("[TinyStudent] Enabled gradient checkpointing")
    except Exception as e:
        print("[TinyStudent] Could not enable gradient checkpointing:", e)

    return student_unet


class TinyDistillTrainer:
    def __init__(self, cfg: DistillConfig, prompts: List[str]):
        self.cfg = cfg

        t_cfg = TeacherConfig(
            height=cfg.height,
            width=cfg.width,
            num_inference_steps=20,
        )
        self.teacher = StableDiffusionTeacher(t_cfg)
        self.device = self.teacher.device

        print("[Trainer] Building tiny student...")
        self.student = build_tiny_student(
            self.teacher.unet,
            device=self.device,
            tiny_channels=cfg.tiny_channels,
        )

        self.optimizer = optim.AdamW(self.student.parameters(), lr=cfg.lr)

        self.dataset = PromptDataset(prompts)
        self.step = 0

        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _one_step(self, batch_prompts: List[str]):
        cfg = self.cfg
        teacher = self.teacher
        student = self.student
        device = self.device

        tokenizer = teacher.tokenizer
        text_encoder = teacher.text_encoder
        scheduler = teacher.scheduler

        # ---- text → embeddings ----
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
            text_embeds_teacher = enc_out.last_hidden_state

        text_embeds_student = text_embeds_teacher.to(dtype=torch.float32)

        # ---- latents + timesteps ----
        height, width = cfg.height, cfg.width
        latent_h, latent_w = height // 8, width // 8

        bsz = len(batch_prompts)
        teacher_dtype = next(teacher.unet.parameters()).dtype

        latents_teacher = torch.randn(
            bsz, 4, latent_h, latent_w,
            device=device,
            dtype=teacher_dtype,
        )
        latents_student = latents_teacher.to(dtype=torch.float32)

        num_train_timesteps = scheduler.config.num_train_timesteps
        timesteps = torch.randint(
            0,
            num_train_timesteps,
            (bsz,),
            device=device,
            dtype=torch.long,
        )

        # ---- teacher ----
        with torch.no_grad():
            teacher_out = teacher.unet(
                latents_teacher,
                timesteps,
                encoder_hidden_states=text_embeds_teacher,
            )
            teacher_pred = teacher_out.sample

        # ---- student ----
        student.train()
        self.optimizer.zero_grad(set_to_none=True)

        student_out = student(
            latents_student,
            timesteps,
            encoder_hidden_states=text_embeds_student,
        )
        student_pred = student_out.sample

        teacher_pred_fp32 = teacher_pred.to(dtype=student_pred.dtype)

        loss = F.mse_loss(student_pred, teacher_pred_fp32)

        if not torch.isfinite(loss):
            print(f"[Trainer] Non-finite loss: {loss.item()}")
            return None

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def save_checkpoint(self, name: str = "student_tiny.pt"):
        path = self.out_dir / name
        torch.save(
            {
                "student_state_dict": self.student.state_dict(),
                "step": self.step,
                "config": self.cfg.__dict__,
            },
            path,
        )
        print(f"[Trainer] Saved checkpoint to {path}")

    def train(self):
        prompts = list(self.dataset.prompts)
        total_steps = self.cfg.max_steps
        bs = self.cfg.batch_size

        print(f"[Trainer] Starting training for {total_steps} steps")

        while self.step < total_steps:
            # простой цикл по промптам
            for start in range(0, len(prompts), bs):
                if self.step >= total_steps:
                    break

                batch_prompts = prompts[start:start + bs]
                self.step += 1

                loss_val = self._one_step(batch_prompts)
                if loss_val is None:
                    print("[Trainer] Stopping due to non-finite loss")
                    return

                print(f"[Trainer] Step {self.step}/{total_steps}, loss={loss_val:.6f}")

                if self.step % self.cfg.save_every == 0:
                    self.save_checkpoint(f"student_tiny_step{self.step}.pt")

        # финальный чекпоинт
        self.save_checkpoint("student_tiny_final.pt")
        print("[Trainer] Training finished.")
