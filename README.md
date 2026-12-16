# SPY Option Pricing with Neural Networks

This project compares feed-forward neural networks with a Black–Scholes benchmark for estimating SPY call option prices from historical option quotes.

## Project status

The current training script:

- Reads SPY option quotes from `spy_2020_2022.csv`.
- Uses call options only. The target is the midpoint of the call bid and ask.
- Uses the underlying SPY price, strike price, days to expiry, and historical volatility as inputs.
- Calculates historical volatility from the previous 20 daily SPY returns, annualized using 252 trading days. The volatility feature is shifted by one day so it uses data available before the quote date.
- Splits quote dates chronologically into training (70%), validation (15%), and test (15%) sets. Quotes from a date stay in the same set.
- Trains and compares three feed-forward networks: one hidden layer with ReLU, two hidden layers with ReLU, and two hidden layers with tanh.
- Uses mean squared error, SGD with a learning rate of 0.01, and early stopping based on validation MSE (up to 100 epochs, patience of 5 epochs).
- Calculates Black–Scholes call prices and reports MSE, MAE, and RMSE for each model on the held-out test set.

The script currently does not compare Adam or SGD with momentum, train put-option models, or create plots.

## Repository contents

- `train_options_nn.py` — data preparation, neural network training, Black–Scholes pricing, and metric comparison.
- `spy_2020_2022.csv` — SPY option quote data used by the script.

## Setup

Use Python 3.10 or newer. From the project directory, install the packages used by the script:

```bash
python -m pip install numpy pandas torch
```

The CSV file must be in the project directory because the script reads `spy_2020_2022.csv` using a relative path.

## Run

From the project directory, run:

```bash
python train_options_nn.py
```

The script prints the number of prepared examples, the date split, training progress, validation metrics, test metrics, and the Black–Scholes assumptions. It trains all three neural networks on each full run. Training time depends on your computer.

## Black–Scholes assumptions

The benchmark uses the European call option formula and date-specific U.S. Treasury rates for the risk-free rate, rather than a single fixed rate. It uses a constant dividend yield of 1.5% and the same historical volatility feature as the neural network. The Treasury rate is intended to reflect the market rate for the quote date; the dividend yield remains a simplifying assumption.

SPY options are American-style and can be exercised before expiry, while this implementation uses the European Black–Scholes formula. Interpret the benchmark with that limitation in mind.

## Metrics

- **MSE**: mean squared error, reported in squared dollars; larger mistakes receive more weight.
- **MAE**: mean absolute error in dollars.
- **RMSE**: square root of MSE, in dollars.

Validation metrics are used to compare neural network configurations. Test metrics compare the trained models with Black–Scholes on the same held-out quote dates.

## Data and modeling notes

Rows with missing or non-positive required values, zero days to expiry, or a call ask below the call bid are discarded. The script does not currently filter unusually wide bid–ask spreads.

This is a research and learning project, not a trading system. Results depend on the quote data, feature choices, and Black–Scholes assumptions. The current implementation covers calls only and uses a simple fixed-rate Black–Scholes benchmark.
