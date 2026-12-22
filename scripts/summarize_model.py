import torch
from torchinfo import summary
from models.idenet import IdeNet, IdeNetSE


def visualize_model_structure() -> None:
    device: torch.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    models = [
        ("IdeNet", IdeNet(avgdown=True)),
        ("IdeNetSE", IdeNetSE(avgdown=True)),
    ]

    for model_name, model in models:
        model = model.to(device)
        summary(
            model=model,
            input_size=(1, 3, 224, 224),
            col_names=["input_size", "output_size", "num_params", "mult_adds"],
            col_width=20,
            row_settings=["depth", "var_names"],
            verbose=1,
        )


if __name__ == "__main__":
    visualize_model_structure()
