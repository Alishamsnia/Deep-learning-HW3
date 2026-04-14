"""Command-line parameters and experiment dataclasses for HW3."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class DataConfig:
    """Dataset and loader settings."""

    data_dir: Path
    cifar10c_dir: Path
    image_size: int
    batch_size: int
    num_workers: int
    subset_train: int | None
    subset_test: int | None


@dataclass
class TrainConfig:
    """Optimization settings for fine-tuning and distillation."""

    epochs: int
    learning_rate: float
    weight_decay: float
    log_interval: int
    label_smoothing: float


@dataclass
class AttackConfig:
    """PGD attack parameters."""

    steps: int
    linf_epsilon: float
    linf_step_size: float
    l2_epsilon: float
    l2_step_size: float
    num_analysis_samples: int
    tsne_samples: int


@dataclass
class DistillationConfig:
    """Knowledge distillation hyperparameters."""

    student_arch: str
    alpha: float
    temperature: float
    epochs: int


@dataclass
class OutputConfig:
    """Output and checkpoint settings."""

    output_dir: Path
    run_name: str
    reuse_checkpoints: bool


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    mode: str
    teacher_arch: str
    seed: int
    device: str
    pretrained: bool
    data: DataConfig
    train: TrainConfig
    attack: AttackConfig
    distill: DistillationConfig
    output: OutputConfig

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the config."""

        return _serialize(asdict(self))


def _serialize(value: Any) -> Any:
    """Convert dataclass output to a JSON-serializable structure."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialize(item) for item in value]
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(
        description="HW3 CIFAR-10 robustness, AugMix, adversarial analysis, and distillation pipeline.",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "train_only", "eval_only", "distill_only"],
        default="full",
        help="Which stages of the homework pipeline to run.",
    )
    parser.add_argument(
        "--teacher-arch",
        choices=["resnet18", "resnet34", "mobilenet_v2"],
        default="resnet18",
        help="Teacher architecture used for standard and AugMix fine-tuning.",
    )
    parser.add_argument(
        "--student-arch",
        choices=["resnet18", "mobilenet_v2"],
        default="mobilenet_v2",
        help="Student architecture used for knowledge distillation.",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Fine-tuning epochs.")
    parser.add_argument("--distill-epochs", type=int, default=5, help="Distillation epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--image-size", type=int, default=224, help="Image resize used by pretrained models.")
    parser.add_argument("--num-workers", type=int, default=2, help="Data loader workers.")
    parser.add_argument("--subset-train", type=int, default=None, help="Optional train subset for quick validation.")
    parser.add_argument("--subset-test", type=int, default=None, help="Optional test subset for quick validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Preferred device. Falls back to CPU if unavailable.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory for CIFAR-10 and CIFAR-10-C data.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where checkpoints, metrics, and figures are saved.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="hw3_cifar10_robustness",
        help="Experiment folder name inside output_dir.",
    )
    parser.add_argument(
        "--reuse-checkpoints",
        action="store_true",
        help="Reuse saved checkpoints when they already exist.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Optional label smoothing for fine-tuning.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=20,
        help="How often to print batch-level training logs.",
    )
    parser.add_argument(
        "--distill-alpha",
        type=float,
        default=0.7,
        help="Weight of the KD loss term.",
    )
    parser.add_argument(
        "--distill-temperature",
        type=float,
        default=4.0,
        help="Temperature used in knowledge distillation.",
    )
    parser.add_argument(
        "--attack-steps",
        type=int,
        default=20,
        help="Number of PGD steps for adversarial evaluation.",
    )
    parser.add_argument(
        "--linf-epsilon",
        type=float,
        default=4.0 / 255.0,
        help="L-infinity epsilon in pixel space.",
    )
    parser.add_argument(
        "--linf-step-size",
        type=float,
        default=1.0 / 255.0,
        help="L-infinity PGD step size in pixel space.",
    )
    parser.add_argument(
        "--l2-epsilon",
        type=float,
        default=0.25,
        help="L2 epsilon in pixel space.",
    )
    parser.add_argument(
        "--l2-step-size",
        type=float,
        default=0.05,
        help="L2 PGD step size in pixel space.",
    )
    parser.add_argument(
        "--num-analysis-samples",
        type=int,
        default=2,
        help="Number of misclassified adversarial examples to save for Grad-CAM.",
    )
    parser.add_argument(
        "--tsne-samples",
        type=int,
        default=200,
        help="How many clean/adv sample pairs to use for t-SNE.",
    )
    return parser


def get_params() -> ExperimentConfig:
    """Parse CLI arguments and return an experiment config."""

    args = build_parser().parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    return ExperimentConfig(
        mode=args.mode,
        teacher_arch=args.teacher_arch,
        seed=args.seed,
        device=args.device,
        pretrained=not args.no_pretrained,
        data=DataConfig(
            data_dir=data_dir,
            cifar10c_dir=data_dir / "CIFAR-10-C",
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            subset_train=args.subset_train,
            subset_test=args.subset_test,
        ),
        train=TrainConfig(
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            log_interval=args.log_interval,
            label_smoothing=args.label_smoothing,
        ),
        attack=AttackConfig(
            steps=args.attack_steps,
            linf_epsilon=args.linf_epsilon,
            linf_step_size=args.linf_step_size,
            l2_epsilon=args.l2_epsilon,
            l2_step_size=args.l2_step_size,
            num_analysis_samples=args.num_analysis_samples,
            tsne_samples=args.tsne_samples,
        ),
        distill=DistillationConfig(
            student_arch=args.student_arch,
            alpha=args.distill_alpha,
            temperature=args.distill_temperature,
            epochs=args.distill_epochs,
        ),
        output=OutputConfig(
            output_dir=output_dir,
            run_name=args.run_name,
            reuse_checkpoints=args.reuse_checkpoints,
        ),
    )
