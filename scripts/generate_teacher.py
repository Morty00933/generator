import argparse

from instantdiff.models.teacher_wrapper import StableDiffusionTeacher, TeacherConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images with teacher (SD 1.5)")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--steps", type=int, default=None, help="Number of diffusion steps")
    parser.add_argument("--guidance", type=float, default=None, help="Guidance scale")
    parser.add_argument("--height", type=int, default=None, help="Image height")
    parser.add_argument("--width", type=int, default=None, help="Image width")
    parser.add_argument("--outdir", type=str, default="outputs_teacher", help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = TeacherConfig()
    teacher = StableDiffusionTeacher(cfg)

    teacher.generate(
        prompts=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height,
        width=args.width,
        seed=args.seed,
        output_dir=args.outdir,
        prefix="teacher",
    )


if __name__ == "__main__":
    main()
