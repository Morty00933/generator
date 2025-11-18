import torch

from instantdiff.models.teacher_wrapper import StableDiffusionTeacher, TeacherConfig


def main():
    cfg = TeacherConfig()
    teacher = StableDiffusionTeacher(cfg)

    device = teacher.device
    dtype = next(teacher.unet.parameters()).dtype

    # Простейший набор промптов (пока без датасета)
    prompts = [
        "a cute cat, digital art",
        "a futuristic city with flying cars, cinematic, 4k",
    ]

    print(f"[DummyTrain] Prompts: {prompts}")

    # 1) Токенизируем текст
    tokenizer = teacher.tokenizer
    text_encoder = teacher.text_encoder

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
        text_embeds = enc_out.last_hidden_state  # [batch, seq_len, hidden]

    print(f"[DummyTrain] text_embeds shape: {text_embeds.shape}, dtype: {text_embeds.dtype}")

    # 2) Создаём случайные латенты в пространстве UNet
    batch_size = len(prompts)
    height, width = cfg.height, cfg.width
    latent_h, latent_w = height // 8, width // 8  # SD 1.5: фактор 8

    latents = torch.randn(
        batch_size,
        4,
        latent_h,
        latent_w,
        device=device,
        dtype=dtype,
    )

    print(f"[DummyTrain] latents shape: {latents.shape}, dtype: {latents.dtype}")

    # 3) Сэмплим таймстепы
    scheduler = teacher.scheduler
    num_train_timesteps = scheduler.config.num_train_timesteps
    timesteps = torch.randint(
        0,
        num_train_timesteps,
        (batch_size,),
        device=device,
        dtype=torch.long,
    )

    print(f"[DummyTrain] timesteps shape: {timesteps.shape}, example: {timesteps[:5]}")

    # Обычно scheduler добавляет шум: latents_noisy = scheduler.add_noise(x0, noise, t)
    # Здесь для простоты считаем, что latents уже зашумлены.

    # 4) Прогоняем через UNet
    unet = teacher.unet
    with torch.no_grad():
        unet_out = unet(
            latents,
            timesteps,
            encoder_hidden_states=text_embeds,
        )
        noise_pred = unet_out.sample  # предсказание шума (или v-параметр в зависимости от настройки)

    print(f"[DummyTrain] noise_pred shape: {noise_pred.shape}, dtype: {noise_pred.dtype}")

    print("[DummyTrain] OK: teacher components work, ready for real training loop.")


if __name__ == "__main__":
    main()
