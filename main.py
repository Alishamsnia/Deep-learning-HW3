"""Main entrypoint for the HW3 CIFAR-10 robustness experiment pipeline."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from models.factory import build_model
from parameters import ExperimentConfig, get_params
from test import (
    evaluate_cifar10c,
    evaluate_loader,
    evaluate_pgd,
    evaluate_transferability,
    get_test_loader,
    save_gradcam_comparison,
    save_tsne_plot,
    write_csv,
    write_json,
)
from train import (
    get_cifar10_loaders,
    profile_model,
    save_json,
    train_classifier,
    distill_student,
)


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested_device: str) -> torch.device:
    """Resolve the requested execution device."""

    if requested_device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested_device)
    if requested_device == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def experiment_root(config: ExperimentConfig) -> Path:
    """Return the base output directory for the run."""

    root = config.output.output_dir / config.output.run_name
    root.mkdir(parents=True, exist_ok=True)
    return root


def prepare_teacher(
    config: ExperimentConfig,
    device: torch.device,
    name: str,
    use_augmix: bool,
) -> tuple[torch.nn.Module, dict[str, object], Path]:
    """Train or reload a teacher model."""

    artifact_dir = experiment_root(config) / name
    checkpoint_path = artifact_dir / "best_model.pt"
    model = build_model(config.teacher_arch, num_classes=10, pretrained=config.pretrained).to(device)
    train_loader, test_loader = get_cifar10_loaders(config.data, config.seed, use_augmix=use_augmix)
    if config.output.reuse_checkpoints and checkpoint_path.exists():
        print(f"Reusing checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        metadata = {"checkpoint_path": str(checkpoint_path), "reused": True}
    else:
        metadata = train_classifier(
            model_name=name,
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            train_config=config.train,
            device=device,
            artifact_dir=artifact_dir,
        )
    save_json(
        {
            "name": name,
            "architecture": config.teacher_arch,
            "use_augmix": use_augmix,
            "profile": profile_model(model, config.data.image_size),
            "training": metadata,
        },
        artifact_dir / "model_details.json",
    )
    return model, metadata, artifact_dir


def prepare_student(
    config: ExperimentConfig,
    teacher: torch.nn.Module,
    teacher_name: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, object], Path]:
    """Train or reload a distilled student model."""

    artifact_dir = experiment_root(config) / f"student_from_{teacher_name}"
    checkpoint_path = artifact_dir / "best_model.pt"
    train_loader, test_loader = get_cifar10_loaders(config.data, config.seed, use_augmix=False)
    if config.output.reuse_checkpoints and checkpoint_path.exists():
        print(f"Reusing checkpoint: {checkpoint_path}")
        student = build_model(
            config.distill.student_arch,
            num_classes=10,
            pretrained=config.pretrained,
        ).to(device)
        student.load_state_dict(torch.load(checkpoint_path, map_location=device))
        metadata = {"checkpoint_path": str(checkpoint_path), "reused": True}
    else:
        student, metadata = distill_student(
            student_name=f"student_from_{teacher_name}",
            teacher=teacher,
            train_loader=train_loader,
            val_loader=test_loader,
            experiment_config=config,
            device=device,
            artifact_dir=artifact_dir,
        )
    save_json(
        {
            "name": f"student_from_{teacher_name}",
            "architecture": config.distill.student_arch,
            "teacher": teacher_name,
            "profile": profile_model(student, config.data.image_size),
            "training": metadata,
        },
        artifact_dir / "model_details.json",
    )
    return student, metadata, artifact_dir


def evaluate_model_bundle(
    model: torch.nn.Module,
    name: str,
    config: ExperimentConfig,
    device: torch.device,
    artifact_dir: Path,
) -> dict[str, float | str]:
    """Run the homework evaluation suite for one model."""

    summary_path = artifact_dir / "evaluation_summary.json"
    if config.output.reuse_checkpoints and summary_path.exists():
        print(f"Reusing evaluation summary: {summary_path}")
        return load_json(summary_path)  # type: ignore[return-value]

    test_loader = get_test_loader(config.data, config.seed)
    clean_metrics = evaluate_loader(model, test_loader, device)
    cifar10c_metrics = evaluate_cifar10c(model, config.data, device, artifact_dir)
    pgd_metrics = evaluate_pgd(model, test_loader, config.attack, device, artifact_dir)
    save_gradcam_comparison(model, test_loader, config.attack, device, artifact_dir / "gradcam_clean_vs_adv.png")
    save_tsne_plot(model, test_loader, config.attack, device, artifact_dir / "tsne_clean_vs_adv.png")
    summary = {
        "name": name,
        "clean_accuracy": clean_metrics["accuracy"],
        "clean_loss": clean_metrics["loss"],
        **cifar10c_metrics,
        **pgd_metrics,
    }
    write_json(summary, artifact_dir / "evaluation_summary.json")
    return summary


def load_json(path: Path) -> dict[str, object]:
    """Load a JSON file from disk."""

    import json

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_report_table(rows: list[dict[str, object]], path: Path) -> None:
    """Save the final summary table used in the report."""

    if rows:
        write_csv(rows, path)


def load_or_compute_transferability(
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    loader,
    config: ExperimentConfig,
    device: torch.device,
    output_path: Path,
) -> dict[str, float]:
    """Reuse saved transferability results when available."""

    if config.output.reuse_checkpoints and output_path.exists():
        print(f"Reusing transferability summary: {output_path}")
        return load_json(output_path)  # type: ignore[return-value]
    result = evaluate_transferability(
        source_model,
        target_model,
        loader,
        config.attack,
        device,
    )
    write_json(result, output_path)
    return result


def run_pipeline(config: ExperimentConfig) -> None:
    """Run the selected stages of the HW3 experiment."""

    set_seed(config.seed)
    device = resolve_device(config.device)
    root = experiment_root(config)
    write_json(config.to_dict(), root / "config.json")
    print(f"Running on device: {device}")

    results_table: list[dict[str, object]] = []

    standard_teacher: torch.nn.Module | None = None
    robust_teacher: torch.nn.Module | None = None
    standard_student: torch.nn.Module | None = None
    robust_student: torch.nn.Module | None = None

    if config.mode in {"full", "train_only", "eval_only", "distill_only"}:
        standard_teacher, _, standard_dir = prepare_teacher(config, device, "teacher_standard", use_augmix=False)
        robust_teacher, _, robust_dir = prepare_teacher(config, device, "teacher_augmix", use_augmix=True)

        if config.mode in {"full", "eval_only"}:
            results_table.append(evaluate_model_bundle(standard_teacher, "teacher_standard", config, device, standard_dir))
            results_table.append(evaluate_model_bundle(robust_teacher, "teacher_augmix", config, device, robust_dir))

    if config.mode in {"full", "distill_only"} and standard_teacher is not None and robust_teacher is not None:
        standard_student, _, standard_student_dir = prepare_student(config, standard_teacher, "teacher_standard", device)
        robust_student, _, robust_student_dir = prepare_student(config, robust_teacher, "teacher_augmix", device)

        if config.mode == "full":
            results_table.append(
                evaluate_model_bundle(standard_student, "student_from_teacher_standard", config, device, standard_student_dir),
            )
            results_table.append(
                evaluate_model_bundle(robust_student, "student_from_teacher_augmix", config, device, robust_student_dir),
            )
            transfer_standard = load_or_compute_transferability(
                standard_teacher,
                standard_student,
                get_test_loader(config.data, config.seed),
                config,
                device,
                standard_student_dir / "transferability.json",
            )
            transfer_robust = load_or_compute_transferability(
                robust_teacher,
                robust_student,
                get_test_loader(config.data, config.seed),
                config,
                device,
                robust_student_dir / "transferability.json",
            )
            results_table[-2].update(transfer_standard)
            results_table[-1].update(transfer_robust)

    save_report_table(results_table, root / "report_table.csv")


def main() -> None:
    """CLI entrypoint."""

    config = get_params()
    run_pipeline(config)


if __name__ == "__main__":
    main()
