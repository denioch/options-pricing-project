"""Predict a sample SPY call price with the saved neural network models."""

from pathlib import Path

import numpy as np
import torch

from train_options_nn import NeuralNetwork


def load_model(checkpoint_path, device):
    """Rebuild a trained network and return its saved input/output scaling."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    metadata = checkpoint["metadata"]
    model = NeuralNetwork(
        input_count=len(checkpoint["feature_names"]),
        hidden_sizes=checkpoint["hidden_sizes"],
        activation=checkpoint["activation"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint, metadata


def predict_price(model, checkpoint, sample, device):
    """Scale a raw sample, predict with the network, and return dollars."""
    x_mean = checkpoint["x_mean"].cpu().numpy()
    x_std = checkpoint["x_std"].cpu().numpy()
    scaled_sample = (sample - x_mean) / x_std
    model_input = torch.as_tensor(scaled_sample, dtype=torch.float32, device=device)

    with torch.no_grad():
        scaled_prediction = model(model_input).item()
    return scaled_prediction * checkpoint["y_std"] + checkpoint["y_mean"]


def main():
    """Load saved checkpoints and print their prices for one sample option."""
    model_directory = Path("model_output")
    checkpoints = sorted(model_directory.glob("*.pt"))
    if not checkpoints:
        raise FileNotFoundError(
            "No saved models found. Run 'python train_options_nn.py' first."
        )

    # One illustrative option, using the same four features as training.
    sample = np.array([[450.0, 450.0, 30.0, 0.20]], dtype=np.float32)
    feature_names = ["stock_price", "strike_price", "days_to_expiry", "volatility"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Sample call option:")
    for name, value in zip(feature_names, sample[0]):
        if name in ("stock_price", "strike_price"):
            print(f"  {name}: ${value:.2f}")
        elif name == "volatility":
            print(f"  {name}: {value:.1%}")
        else:
            print(f"  {name}: {value:.1f}")

    print("\nModel price predictions:")
    for checkpoint_path in checkpoints:
        model, checkpoint, metadata = load_model(checkpoint_path, device)
        price = predict_price(model, checkpoint, sample, device)
        optimizer = metadata.get("optimizer", "SGD")
        print(f"  {metadata['name']} + {optimizer}: ${price:.2f}")


if __name__ == "__main__":
    main()
