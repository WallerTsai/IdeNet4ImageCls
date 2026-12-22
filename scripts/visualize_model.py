from pathlib import Path

from torchview import draw_graph

from models.idenet import IdeNet, IdeNetSE


def render_graph(model_graph, output_dir: Path, filename: str) -> None:
    """将 torchview 生成的结构图保存为 PNG 和 SVG 两种格式。"""
    model_graph.visual_graph.graph_attr.update(fontname="Microsoft YaHei")
    model_graph.visual_graph.node_attr.update(fontname="Microsoft YaHei")
    model_graph.visual_graph.edge_attr.update(fontname="Microsoft YaHei")

    model_graph.visual_graph.render(
        filename=filename,
        directory=str(output_dir),
        format="png",
        cleanup=True,
    )

    model_graph.visual_graph.render(
        filename=filename,
        directory=str(output_dir),
        format="svg",
        cleanup=True,
    )


def draw_one_model(model, model_name: str, file_prefix: str, output_dir: Path, device: str) -> None:
    """绘制单个模型的简洁版和详细版结构图。"""
    model = model.to(device)
    model.eval()

    simple_graph = draw_graph(
        model,
        input_size=(1, 3, 224, 224),
        device=device,
        graph_name=f"{model_name}_Simple",
        depth=2,
        expand_nested=False,
        graph_dir="TB",
        hide_inner_tensors=True,
        hide_module_functions=True,
        show_shapes=True,
        save_graph=False,
    )

    render_graph(
        model_graph=simple_graph,
        output_dir=output_dir,
        filename=f"{file_prefix}_torchview_simple",
    )

    detail_graph = draw_graph(
        model,
        input_size=(1, 3, 224, 224),
        device=device,
        graph_name=f"{model_name}_Detail",
        depth=5,
        expand_nested=True,
        graph_dir="TB",
        hide_inner_tensors=False,
        hide_module_functions=False,
        show_shapes=True,
        save_graph=False,
    )

    render_graph(
        model_graph=detail_graph,
        output_dir=output_dir,
        filename=f"{file_prefix}_torchview_detail",
    )

    print(f"{model_name} 的简洁版和详细版结构图已保存。")


def visualize_with_torchview() -> None:
    """使用 torchview 绘制 IdeNet 和 IdeNetSE 的网络结构图。"""
    project_root = Path.cwd()
    output_dir = project_root / "model_artifacts" / "model_graph"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"当前项目运行目录: {project_root}")
    print(f"模型结构图输出目录: {output_dir}")

    device = "cpu"
    models = [
        ("IdeNet", "idenet", IdeNet(avgdown=True)),
        ("IdeNetSE", "idenet_se", IdeNetSE(avgdown=True)),
    ]

    for model_name, file_prefix, model in models:
        draw_one_model(
            model=model,
            model_name=model_name,
            file_prefix=file_prefix,
            output_dir=output_dir,
            device=device,
        )

    print(f"两个模型的结构图已全部保存到: {output_dir}")


if __name__ == "__main__":
    visualize_with_torchview()
