from pathlib import Path

import torch
import torch.nn as nn
from thop import profile

from models.idenet import IdeNet, IdeNetSE


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total_params, trainable_params


def profile_model(model: nn.Module, input_size: tuple[int, int, int, int], device: torch.device):
    model = model.to(device)
    model.eval()

    total_params, trainable_params = count_parameters(model)
    dummy_input = torch.randn(input_size).to(device)

    with torch.no_grad():
        macs, _ = profile(model, inputs=(dummy_input,), verbose=False)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "params_m": total_params / 1e6,
        "macs_g": macs / 1e9,
        "gflops": macs * 2 / 1e9,
    }


def build_markdown(results: dict[str, dict[str, float]]) -> str:
    lines = [
        "# 模型参数量与 FLOPs 统计",
        "",
        "| 模型 | 总参数量 | 可训练参数量 | 参数量(M) | MACs(G) | FLOPs(G) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for model_name, result in results.items():
        lines.append(
            "| {model_name} | {total_params:,} | {trainable_params:,} | {params_m:.4f} | {macs_g:.4f} | {gflops:.4f} |".format(
                model_name=model_name,
                total_params=int(result["total_params"]),
                trainable_params=int(result["trainable_params"]),
                params_m=float(result["params_m"]),
                macs_g=float(result["macs_g"]),
                gflops=float(result["gflops"]),
            )
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    project_root = Path.cwd()
    output_dir = project_root / "model_artifacts" / "model_profile"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    input_size = (1, 3, 224, 224)

    models = {
        "IdeNet": IdeNet(avgdown=True),
        "IdeNetSE": IdeNetSE(avgdown=True),
    }

    results = {
        model_name: profile_model(model, input_size, device)
        for model_name, model in models.items()
    }

    output_file = output_dir / "model_profile_summary.md"
    output_file.write_text(build_markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
