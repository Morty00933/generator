import argparse

from instantdiff.training.distill_trainer import DistillConfig, TinyDistillTrainer


def parse_args():
    p = argparse.ArgumentParser(description="Train tiny student via distillation from SD 1.5")
    p.add_argument("--steps", type=int, default=50, help="Total training steps")
    p.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    p.add_argument("--height", type=int, default=384, help="Training image height")
    p.add_argument("--width", type=int, default=384, help="Training image width")
    p.add_argument("--save-every", type=int, default=25, help="Checkpoint every N steps")
    p.add_argument("--outdir", type=str, default="models", help="Directory to save checkpoints")
    return p.parse_args()


def main():
    args = parse_args()

    cfg = DistillConfig(
        height=args.height,
        width=args.width,
        lr=args.lr,
        max_steps=args.steps,
        save_every=args.save_every,
        out_dir=args.outdir,
        batch_size=1,
    )

    # пока просто фиксированный список промптов
    prompts = [
        "a cute cat, digital art",
        "a futuristic city with flying cars, cinematic, 4k",
        "a dragon flying over a medieval castle, concept art",
        "beautiful landscape with mountains and lake, sunrise, 4k",
        "a portrait of a medieval knight, hyperrealistic",
        "a cozy living room with a fireplace, 3d render",
    ]

    trainer = TinyDistillTrainer(cfg, prompts)
    trainer.train()


if __name__ == "__main__":
    main()
