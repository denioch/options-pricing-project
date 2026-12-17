"""Plot saved test-set MSE, MAE, and RMSE comparisons."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    """Read metrics from training and save a three-panel comparison chart."""
    metrics_path = Path("model_output/performance_metrics.csv")
    if not metrics_path.exists():
        raise FileNotFoundError(
            "Performance metrics not found. Run 'python train_options_nn.py' first."
        )

    metrics = pd.read_csv(metrics_path)
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    if test_metrics.empty:
        raise ValueError("The metrics file has no test-set results to plot.")

    model_names = test_metrics["model"].tolist()
    metric_specs = [
        ("MSE", "Mean squared error ($²)"),
        ("MAE", "Mean absolute error ($)"),
        ("RMSE", "Root mean squared error ($)"),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for axis, (column, title) in zip(axes, metric_specs):
        bars = axis.bar(model_names, test_metrics[column], color="#4472C4")
        axis.set_title(title)
        axis.set_ylabel("Error")
        axis.tick_params(axis="x", labelrotation=35)
        axis.bar_label(bars, fmt="%.2f", padding=3)

    figure.suptitle("Test-set option pricing performance")
    output_path = Path("model_output/performance_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    print(f"Saved performance plot to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
