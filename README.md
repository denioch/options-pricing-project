# SPY Option Pricing with Neural Networks

This project compares feed-forward neural networks with a Black-Scholes benchmark for estimating SPY call option prices from historical option quotes.

## Current workflow

The training script (`train_options_nn.py`):

- Reads SPY option quotes from `spy_2020_2022.csv` and uses call options only.
- Uses the midpoint of each call's bid and ask as the target price.
- Uses the underlying price, strike price, days to expiry, and historical volatility as model inputs.
- Calculates annualized historical volatility from the previous 20 daily SPY returns. The calculation is shifted by one day so it only uses earlier prices.
- Splits quote dates chronologically into training (70%), validation (15%), and test (15%) sets, keeping all quotes from a date together.
- Trains three feed-forward network configurations with SGD: one hidden layer with ReLU, two hidden layers with ReLU, and two hidden layers with tanh.
- Selects the two strongest architectures by validation MSE, then trains Adam versions of those two architectures.
- Uses early stopping based on validation MSE (up to 100 epochs, with a patience of 5 epochs). SGD uses a learning rate of 0.01; Adam uses 0.001.
- Saves each best-validation checkpoint under `model_output/` and reuses it on later runs when the data and training settings match.
- Compares the three SGD models and two selected Adam models with Black-Scholes using MSE, MAE, and RMSE on the same held-out test quotes.

The Black-Scholes benchmark uses the European call formula, date-specific 3-month U.S. Treasury rates from `DGS3MO.csv`, and a constant 1.5% dividend yield. The rate for a quote date is filled forward from the latest available Treasury observation. If the Treasury file is missing, the script falls back to a constant 2% rate. The benchmark uses the same historical volatility feature as the neural networks.

## Repository files

- `train_options_nn.py` — prepares data, trains and evaluates the neural networks, and calculates Black-Scholes prices.
- `demo_neural_network.py` — loads saved neural network checkpoints and predicts a sample option price.
- `demo_black_scholes.py` — quick single-example Black-Scholes pricing calculation.
- `plot_performance.py` — plots test-set MSE, MAE, and RMSE from the saved metrics CSV.
- `spy_2020_2022.csv` — SPY option quote data used for model training and testing.
- `DGS3MO.csv` — daily 3-month Treasury rate observations used by the Black-Scholes benchmark.
- `requirements.txt` — pinned Python package dependencies.
- `model_output/` — generated folder containing saved neural network checkpoints after training.

## Setup

Use Python 3.10 or newer. From the project directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Keep `spy_2020_2022.csv` and `DGS3MO.csv` in the project directory when running the training script. The options data file is large, and the full training run can take a while.

## Quick neural-network demo

Run a small feed-forward network demo:

```bash
python demo_neural_network.py
```

The demo loads each saved model in `model_output/`, uses its saved architecture and scaling values, and prints its price prediction for one sample call. Run `python train_options_nn.py` first to create the checkpoints. The demo itself does not train the networks or load the large options CSV.

For a direct Black-Scholes calculation without neural network training, run:

```bash
python demo_black_scholes.py
```

## Train and compare models

From the project directory, run:

```bash
python train_options_nn.py
```

The script prints data split sizes, neural network training progress, validation metrics, and a final test-set comparison of all five neural network runs with Black-Scholes. On the first run it trains the networks and saves their best checkpoints. Later runs reuse those checkpoints when the training and validation data and training settings match. The script still reads and prepares the CSV data on each run. Remove `model_output/` if you want to train the networks again from scratch.

The script also saves validation and test metrics to `model_output/performance_metrics.csv`. After running the training script, create and view a test-set performance chart with:

```bash
python plot_performance.py
```

The chart is saved as `model_output/performance_comparison.png`.

## Metrics

- **MSE**: mean squared error, reported in squared dollars; larger errors have more influence.
- **MAE**: mean absolute error in dollars.
- **RMSE**: square root of MSE, in dollars.

Validation results are used to compare the neural network configurations. The test set is reserved for the final comparison.

## Limitations and next steps

The benchmark assumes European exercise, while SPY options are American-style. The dividend yield is fixed at 1.5%, and the risk-free rate uses the 3-month Treasury series rather than a maturity-matched yield for each contract. The script filters missing or non-positive required values, expired options, and quotes where ask is below bid, but it does not currently filter unusually wide bid-ask spreads.

The current optimizer comparison covers Adam and plain SGD; it does not include SGD with momentum. The project covers calls only. The performance chart compares overall test metrics; more detailed error plots by moneyness, option price, and time to expiry remain possible follow-up work.
