"""Quick sample input/output demo for the Black-Scholes call pricer."""

from train_options_nn import black_scholes_call


def main():
    # One illustrative at-the-money SPY call quote.
    stock_price = 450.0
    strike_price = 450.0
    days_to_expiry = 30.0
    historical_volatility = 0.20
    risk_free_rate = 0.05
    dividend_yield = 0.015

    estimated_price = black_scholes_call(
        stock_price,
        strike_price,
        days_to_expiry,
        historical_volatility,
        risk_free_rate,
        dividend_yield,
    )

    print("Sample SPY call option input:")
    print(f"  Stock price: ${stock_price:.2f}")
    print(f"  Strike price: ${strike_price:.2f}")
    print(f"  Days to expiry: {days_to_expiry:.0f}")
    print(f"  Volatility: {historical_volatility:.1%}")
    print(f"  Risk-free rate: {risk_free_rate:.1%}")
    print(f"  Dividend yield: {dividend_yield:.1%}")
    print(f"Black-Scholes estimated call price: ${float(estimated_price):.2f}")


if __name__ == "__main__":
    main()
