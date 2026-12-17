import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# Shared settings for all neural network configurations.
MAXIMUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 5
BATCH_SIZE = 4096
LEARNING_RATE = 0.01
ADAM_LEARNING_RATE = 0.001
MODEL_DIRECTORY = Path("model_output")
MODEL_VERSION = 1


class NeuralNetwork(nn.Module):
    

    def __init__(self, input_count, hidden_sizes, activation="relu"):
        super().__init__()
        if activation not in ("relu", "tanh"):
            raise ValueError("activation must be 'relu' or 'tanh'")

        self.activation = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.hidden_layers = nn.ModuleList()
        previous_size = input_count
        for hidden_size in hidden_sizes:
            self.hidden_layers.append(nn.Linear(previous_size, hidden_size))
            previous_size = hidden_size
        self.output_layer = nn.Linear(previous_size, 1)

    def forward(self, inputs):
        values = inputs
        for layer in self.hidden_layers:
            values = self.activation(layer(values))
        return self.output_layer(values)


def load_option_data(csv_path):
    
    data = pd.read_csv(csv_path, skipinitialspace=True)
    data.columns = data.columns.str.strip().str.strip("[]")

    quote_dates = pd.to_datetime(data["QUOTE_DATE"], errors="coerce")

    # Use only earlier SPY daily prices to calculate annualized 20-day volatility.
    daily_prices = pd.DataFrame({
        "quote_date": quote_dates,
        "stock_price": data["UNDERLYING_LAST"],
    }).dropna()
    daily_prices = daily_prices.groupby("quote_date")["stock_price"].last().sort_index()
    daily_returns = np.log(daily_prices / daily_prices.shift(1))
    historical_volatility = daily_returns.rolling(window=20).std().shift(1) * np.sqrt(252)

    options = pd.DataFrame({
        "quote_date": quote_dates,
        "stock_price": data["UNDERLYING_LAST"],
        "strike_price": data["STRIKE"],
        "days_to_expiry": data["DTE"],
        "volatility": quote_dates.map(historical_volatility),
        "option_price": (data["C_BID"] + data["C_ASK"]) / 2,
    })

    valid_quotes = (
        options.notna().all(axis=1)
        & (options["stock_price"] > 0)
        & (options["strike_price"] > 0)
        & (options["days_to_expiry"] > 0)
        & (options["volatility"] > 0)
        & (options["option_price"] > 0)
        & (data["C_ASK"] >= data["C_BID"])
    )
    options = options.loc[valid_quotes].copy()
    print(f"Prepared call option examples: {len(options):,}")
    print("\nFirst five examples:")
    print(options.drop(columns="quote_date").head())
    return options


def split_by_date(options):
    #Split chronologically by quote date into 70%/15%/15% sets.
    quote_dates = options["quote_date"].sort_values().unique()
    if len(quote_dates) < 3:
        raise ValueError("Need at least three distinct quote dates to split the data.")

    training_end = int(len(quote_dates) * 0.70)
    validation_end = int(len(quote_dates) * 0.85)
    training_end = max(1, training_end)
    validation_end = max(training_end + 1, validation_end)
    validation_end = min(validation_end, len(quote_dates) - 1)
    last_training_date = quote_dates[training_end - 1]
    last_validation_date = quote_dates[validation_end - 1]

    training_rows = options["quote_date"] <= last_training_date
    validation_rows = (
        (options["quote_date"] > last_training_date)
        & (options["quote_date"] <= last_validation_date)
    )
    test_rows = options["quote_date"] > last_validation_date

    print(f"\nTraining examples: {training_rows.sum():,}")
    print(f"Validation examples: {validation_rows.sum():,}")
    print(f"Test examples: {test_rows.sum():,}")
    print(f"Last training date: {last_training_date}")
    print(f"First validation date: {options.loc[validation_rows, 'quote_date'].min()}")
    print(f"First test date: {options.loc[test_rows, 'quote_date'].min()}")

    return training_rows, validation_rows, test_rows


def prepare_arrays(options, training_rows, validation_rows, test_rows):
    
    feature_columns = ["stock_price", "strike_price", "days_to_expiry", "volatility"]
    X_train = options.loc[training_rows, feature_columns].to_numpy(dtype=np.float32)
    X_validation = options.loc[validation_rows, feature_columns].to_numpy(dtype=np.float32)
    X_test = options.loc[test_rows, feature_columns].to_numpy(dtype=np.float32)
    y_train = options.loc[training_rows, "option_price"].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_validation = options.loc[validation_rows, "option_price"].to_numpy(dtype=np.float32).reshape(-1, 1)
    y_test = options.loc[test_rows, "option_price"].to_numpy(dtype=np.float32).reshape(-1, 1)

    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    x_std[x_std == 0] = 1
    X_train = (X_train - x_mean) / x_std
    X_validation = (X_validation - x_mean) / x_std
    X_test = (X_test - x_mean) / x_std

    y_mean = y_train.mean()
    y_std = y_train.std()
    if y_std == 0:
        raise ValueError("Training option prices have no variation.")
    y_train_scaled = (y_train - y_mean) / y_std

    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": y_train_scaled,
        "y_train_dollars": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
        "y_mean": y_mean,
        "y_std": y_std,
        "x_mean": x_mean,
        "x_std": x_std,
    }


def predict_prices(model, features, device, y_mean, y_std):
    
    model.eval()
    batches = DataLoader(torch.from_numpy(features), batch_size=BATCH_SIZE)
    predictions = []
    with torch.no_grad():
        for batch_X in batches:
            predictions.append(model(batch_X.to(device)).cpu().numpy())
    return np.concatenate(predictions, axis=0) * y_std + y_mean


def train_configuration(configuration, arrays, device, seed, optimizer_name="SGD"):
    """Train one network, using validation MSE for early stopping."""
    torch.manual_seed(seed)
    model = NeuralNetwork(
        input_count=arrays["X_train"].shape[1],
        hidden_sizes=configuration["hidden_sizes"],
        activation=configuration["activation"],
    ).to(device)

    training_data = TensorDataset(
        torch.from_numpy(arrays["X_train"]), torch.from_numpy(arrays["y_train"])
    )
    validation_y_scaled = (
        (arrays["y_validation"] - arrays["y_mean"]) / arrays["y_std"]
    ).astype(np.float32)
    validation_data = TensorDataset(
        torch.from_numpy(arrays["X_validation"]), torch.from_numpy(validation_y_scaled)
    )
    training_batches = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True)
    validation_batches = DataLoader(validation_data, batch_size=BATCH_SIZE)

    loss_function = nn.MSELoss()
    if optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LEARNING_RATE)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    best_validation_mse = float("inf")
    best_weights = None
    best_epoch = 0
    epochs_without_improvement = 0
    y_std = arrays["y_std"]

    print(f"\nTraining {configuration['name']} with {optimizer_name} ...")
    for epoch in range(MAXIMUM_EPOCHS):
        model.train()
        for batch_X, batch_y in training_batches:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_X), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in validation_batches:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                validation_loss += loss_function(model(batch_X), batch_y).item() * len(batch_X)
        validation_mse = validation_loss / len(validation_data)

        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  Epoch {epoch + 1}/{MAXIMUM_EPOCHS}, "
                f"validation MSE: ${validation_mse * y_std ** 2:.4f} squared"
            )
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping after epoch {epoch + 1}.")
            break

    model.load_state_dict(best_weights)
    print(f"  Best checkpoint: epoch {best_epoch}.")
    return model, best_epoch


def black_scholes_call(stock, strike, days, volatility, risk_free_rate, dividend_yield):
    #european call prices using black scholes
    years = days / 365.0
    root_time = np.sqrt(years)
    d1 = (
        np.log(stock / strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility ** 2) * years
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    n_d1 = torch.special.ndtr(torch.as_tensor(d1, dtype=torch.float64)).numpy()
    n_d2 = torch.special.ndtr(torch.as_tensor(d2, dtype=torch.float64)).numpy()
    return stock * np.exp(-dividend_yield * years) * n_d1 - (
        strike * np.exp(-risk_free_rate * years) * n_d2
    )


def load_risk_free_rates(csv_path="DGS3MO.csv"):
    # 3-month treasury rate for each day, downloaded from FRED (series DGS3MO)
    # returns None if the file is missing
    if not Path(csv_path).exists():
        return None
    rates = pd.read_csv(csv_path)
    rates.columns = ["date", "rate"]
    rates["date"] = pd.to_datetime(rates["date"])
    rates["rate"] = pd.to_numeric(rates["rate"], errors="coerce") / 100  # percent -> decimal
    return rates.set_index("date")["rate"].ffill()  # holidays use the previous day's rate


def get_training_data_signature(arrays):
    """Hash the train and validation arrays to detect changed data."""
    digest = hashlib.sha256()
    for key in ("X_train", "y_train", "X_validation", "y_validation"):
        values = np.ascontiguousarray(arrays[key])
        digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def load_saved_network(checkpoint_path, configuration, metadata, device):
    """Load a matching saved network; return None if it is missing or stale."""
    if not checkpoint_path.exists():
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint["metadata"] != metadata:
        return None

    model = NeuralNetwork(
        input_count=4,
        hidden_sizes=configuration["hidden_sizes"],
        activation=configuration["activation"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"Loading saved model: {checkpoint_path}")
    return model, checkpoint["best_epoch"]


def save_network(model, best_epoch, configuration, metadata, arrays, checkpoint_path):
    """Save weights, network settings, and the feature scaling values."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "metadata": metadata,
        "best_epoch": best_epoch,
        "hidden_sizes": configuration["hidden_sizes"],
        "activation": configuration["activation"],
        "feature_names": ["stock_price", "strike_price", "days_to_expiry", "volatility"],
        "x_mean": torch.as_tensor(arrays["x_mean"]),
        "x_std": torch.as_tensor(arrays["x_std"]),
        "y_mean": float(arrays["y_mean"]),
        "y_std": float(arrays["y_std"]),
    }, checkpoint_path)
    print(f"Saved model: {checkpoint_path}")


def train_networks(arrays):
    # Compare all architectures with SGD, then compare Adam on the best two.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    data_signature = get_training_data_signature(arrays)
    configurations = [
        {"name": "1 layer ReLU (current)", "hidden_sizes": [16], "activation": "relu"},
        {"name": "2 layers ReLU", "hidden_sizes": [32, 16], "activation": "relu"},
        {"name": "2 layers tanh", "hidden_sizes": [16, 16], "activation": "tanh"},
    ]
    def train_or_load(configuration, optimizer_name, seed):
        model_filename = configuration["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        optimizer_suffix = "" if optimizer_name == "SGD" else "_adam"
        checkpoint_path = MODEL_DIRECTORY / f"{model_filename}{optimizer_suffix}.pt"
        metadata = {
            "model_version": MODEL_VERSION,
            "data_signature": data_signature,
            "name": configuration["name"],
            "hidden_sizes": configuration["hidden_sizes"],
            "activation": configuration["activation"],
            "maximum_epochs": MAXIMUM_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE if optimizer_name == "SGD" else ADAM_LEARNING_RATE,
        }
        if optimizer_name != "SGD":
            metadata["optimizer"] = optimizer_name

        saved_network = load_saved_network(
            checkpoint_path, configuration, metadata, device
        )
        if saved_network is None:
            model, best_epoch = train_configuration(
                configuration, arrays, device, seed, optimizer_name
            )
            save_network(
                model, best_epoch, configuration, metadata, arrays, checkpoint_path
            )
        else:
            model, best_epoch = saved_network

        return {
            "name": f"{configuration['name']} + {optimizer_name}",
            "best_epoch": best_epoch,
            "validation_prediction": predict_prices(
                model, arrays["X_validation"], device,
                arrays["y_mean"], arrays["y_std"]
            ),
            "test_prediction": predict_prices(
                model, arrays["X_test"], device,
                arrays["y_mean"], arrays["y_std"]
            ),
        }

    trained_networks = []
    for number, configuration in enumerate(configurations):
        trained_networks.append(train_or_load(configuration, "SGD", 42 + number))

    # Select architectures using validation MSE, then train Adam counterparts.
    best_architectures = sorted(
        trained_networks,
        key=lambda network: calculate_metrics(
            arrays["y_validation"], network["validation_prediction"]
        )["MSE"],
    )[:2]
    print("\nBest architectures by SGD validation MSE:")
    for network in best_architectures:
        print(f"  {network['name']}")

    for number, best_network in enumerate(best_architectures):
        configuration = next(
            config for config in configurations
            if config["name"] == best_network["name"].split(" + ")[0]
        )
        trained_networks.append(
            train_or_load(configuration, "Adam", seed=100 + number)
        )

    return trained_networks


def calculate_black_scholes_prices(options, test_rows):
    
    # use black scholes as a comparison
    dividend_yield = 0.015
    test_options = options.loc[test_rows]
    rates = load_risk_free_rates()
    if rates is None:
        # no rates file: use 2% for every option
        risk_free_rate = np.full(len(test_options), 0.02)
    else:
        # rate on each quote date (or the last day before it); 2% if a date has no real rate
        risk_free_rate = (
            rates.reindex(test_options["quote_date"], method="ffill").fillna(0.02).to_numpy()
        )
    predictions = black_scholes_call(
        test_options["stock_price"].to_numpy(),
        test_options["strike_price"].to_numpy(),
        test_options["days_to_expiry"].to_numpy(),
        test_options["volatility"].to_numpy(),
        risk_free_rate,
        dividend_yield,
    )
    assumptions = {"risk_free_rate": np.mean(risk_free_rate), "dividend_yield": dividend_yield}
    return predictions, assumptions


def calculate_metrics(actual, predicted):
    
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    mse = np.mean((predicted - actual) ** 2)
    mae = np.mean(np.abs(predicted - actual))
    rmse = np.sqrt(mse)
    return {"MSE": mse, "MAE": mae, "RMSE": rmse}


def evaluate_models(arrays, trained_networks, black_scholes_prediction, assumptions):
    metric_rows = []
    print("\nValidation metrics (use these to choose a neural network):")
    for network in trained_networks:
        metrics = calculate_metrics(arrays["y_validation"], network["validation_prediction"])
        metric_rows.append({"split": "validation", "model": network["name"], **metrics})
        print(
            f"{network['name']:<25} "
            f"MSE=${metrics['MSE']:.4f} squared  "
            f"MAE=${metrics['MAE']:.4f}  RMSE=${metrics['RMSE']:.4f}"
        )

    print("\nTest metrics (same held-out quotes for every model):")
    test_results = []
    for network in trained_networks:
        metrics = calculate_metrics(arrays["y_test"], network["test_prediction"])
        test_results.append((network["name"], metrics))
        metric_rows.append({"split": "test", "model": network["name"], **metrics})
    black_scholes_metrics = calculate_metrics(arrays["y_test"], black_scholes_prediction)
    test_results.append(("Black-Scholes", black_scholes_metrics))
    metric_rows.append({"split": "test", "model": "Black-Scholes", **black_scholes_metrics})

    for name, metrics in test_results:
        print(
            f"{name:<25} "
            f"MSE=${metrics['MSE']:.4f} squared  "
            f"MAE=${metrics['MAE']:.4f}  RMSE=${metrics['RMSE']:.4f}"
        )

    print(
        f"\nBlack-Scholes assumptions: average risk-free rate="
        f"{assumptions['risk_free_rate']:.1%}, "
        f"dividend yield={assumptions['dividend_yield']:.1%}; European call formula."
    )
    return pd.DataFrame(metric_rows)


def main():
    
    csv_path = Path("spy_2020_2022.csv")
    options = load_option_data(csv_path)
    training_rows, validation_rows, test_rows = split_by_date(options)
    arrays = prepare_arrays(options, training_rows, validation_rows, test_rows)

    trained_networks = train_networks(arrays)
    black_scholes_prediction, assumptions = calculate_black_scholes_prices(options, test_rows)
    metrics = evaluate_models(arrays, trained_networks, black_scholes_prediction, assumptions)
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    metrics_path = MODEL_DIRECTORY / "performance_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved performance metrics to {metrics_path}")
    return {
        "arrays": arrays,
        "neural_networks": trained_networks,
        "black_scholes_prediction": black_scholes_prediction,
        "black_scholes_assumptions": assumptions,
        "metrics": metrics,
    }


if __name__ == "__main__":
    main()
