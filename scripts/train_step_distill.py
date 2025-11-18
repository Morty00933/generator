import torch
import torch.nn.functional as F
from torch import optim

from diffusers.models import UNet2DConditionModel

from instantdiff.models.teacher_wrapper import StableDiffusionTeacher, TeacherConfig


def main():
    # 1) Инициализируем teacher (FP16 внутри пайплайна)
    cfg = TeacherConfig(
        height=384,
        width=384,
        num_inference_steps=20,
    )
    teacher = StableDiffusionTeacher(cfg)

    device = teacher.device
    teacher_dtype = next(teacher.unet.parameters()).dtype  # ожидаемо torch.float16

    # 2) Строим student UNet в FP32
    print("[Distill] Building student UNet from teacher config (FP32)")
    student_unet = UNet2DConditionModel.from_config(teacher.unet.config)
    student_unet = student_unet.to(device=device, dtype=torch.float32)

    try:
        student_unet.enable_gradient_checkpointing()
        print("[Distill] Enabled gradient checkpointing for student")
    except Exception as e:
        print("[Distill] Could not enable gradient checkpointing:", e)

    optimizer = optim.AdamW(student_unet.parameters(), lr=5e-5)  # чуть поменьше lr

    prompts = [
        "a cute cat, digital art",
        "a futuristic city with flying cars, cinematic, 4k",
        "a dragon flying over a medieval castle, concept art",
        "beautiful landscape with mountains and lake, sunrise, 4k",
    ]
    batch_size = 1  # экономим память

    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder
    scheduler = teacher.scheduler

    step = 0
    for start in range(0, len(prompts), batch_size):
        step += 1
        batch_prompts = prompts[start:start + batch_size]
        print(f"[Distill] Step {step}, prompts: {batch_prompts}")

        # ---- текст → эмбеддинги (выход teacher'а будет в teacher_dtype) ----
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
            text_embeds_teacher = enc_out.last_hidden_state  # [B, seq_len, hidden]

        # Для student делаем FP32-копию
        text_embeds_student = text_embeds_teacher.to(dtype=torch.float32)

        # ---- латенты + timesteps ----
        height, width = cfg.height, cfg.width
        latent_h, latent_w = height // 8, width // 8

        bsz = len(batch_prompts)

        # латенты в dtype teacher'а
        latents_teacher = torch.randn(
            bsz, 4, latent_h, latent_w,
            device=device,
            dtype=teacher_dtype,
        )

        # и FP32-копия для student'а
        latents_student = latents_teacher.to(dtype=torch.float32)

        num_train_timesteps = scheduler.config.num_train_timesteps
        timesteps = torch.randint(
            0,
            num_train_timesteps,
            (bsz,),
            device=device,
            dtype=torch.long,
        )

        # ---- teacher предсказание (no grad, FP16) ----
        with torch.no_grad():
            teacher_out = teacher.unet(
                latents_teacher,
                timesteps,
                encoder_hidden_states=text_embeds_teacher,
            )
            teacher_pred = teacher_out.sample  # half

        # ---- student + loss (FP32) ----
        student_unet.train()
        optimizer.zero_grad(set_to_none=True)

        student_out = student_unet(
            latents_student,
            timesteps,
            encoder_hidden_states=text_embeds_student,
        )
        student_pred = student_out.sample  # float32

        # приводим teacher_pred к dtype student'а
        teacher_pred_fp32 = teacher_pred.to(dtype=student_pred.dtype)

        loss = F.mse_loss(student_pred, teacher_pred_fp32)
        if not torch.isfinite(loss):
            print(f"[Distill] Step {step} got non-finite loss: {loss.item()}")
            break

        print(f"[Distill] Step {step} loss: {loss.item():.6f}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_unet.parameters(), max_norm=1.0)
        optimizer.step()

    print("[Distill] Finished dummy distillation run. Student updated few steps.")


if __name__ == "__main__":
    main()
