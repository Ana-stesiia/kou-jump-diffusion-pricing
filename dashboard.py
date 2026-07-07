"""
Interactive option-pricing dashboard for the Kou jump-diffusion model.

Fetches market data with yfinance, estimates jump parameters from
historical returns, prices the selected option with the closed-form
Kou formula, and compares it to the quoted market price.

Run:  python dashboard.py
"""

import tkinter as tk
from datetime import datetime
from tkinter import messagebox, ttk

import numpy as np
import yfinance as yf

from kou_model import (estimate_jump_parameters, kou_european_call,
                       kou_european_put)

RISK_FREE_RATE = 0.045
HISTORY_START = "2022-01-01"
DATE_FORMAT = "%Y-%m-%d"


def fetch_history(ticker, start_date):
    """Daily close prices from start_date until today."""
    stock = yf.Ticker(ticker)
    data = stock.history(start=start_date,
                         end=datetime.today().strftime(DATE_FORMAT))
    return stock, data["Close"]


def fetch_option_chain(stock, maturity_date):
    """Spot price and the option chain for the given expiration date."""
    spot_price = stock.history(period="1d")["Close"].iloc[-1]
    if maturity_date not in stock.options:
        raise ValueError(
            f"Expiration {maturity_date} not available. "
            f"Nearest available dates: {', '.join(stock.options[:5])}")
    chain = stock.option_chain(maturity_date)
    return spot_price, chain.calls, chain.puts


class OptionDashboard(tk.Tk):
    """Simple Tkinter front end for Kou model pricing."""

    def __init__(self):
        super().__init__()
        self.title("Kou Model Option Pricing")
        self.geometry("620x420")

        fields = [
            ("Ticker:", "ticker_entry"),
            (f"Maturity date ({DATE_FORMAT.replace('%', '').upper()}):",
             "maturity_entry"),
            ("Strike price:", "strike_entry"),
        ]
        for row, (label, attr) in enumerate(fields):
            ttk.Label(self, text=label).grid(row=row, column=0,
                                             padx=10, pady=10, sticky="w")
            entry = ttk.Entry(self)
            entry.grid(row=row, column=1, padx=10, pady=10)
            setattr(self, attr, entry)

        ttk.Label(self, text="Option type:").grid(row=3, column=0,
                                                  padx=10, pady=10, sticky="w")
        self.option_type_var = tk.StringVar(value="call")
        ttk.Combobox(self, textvariable=self.option_type_var,
                     values=["call", "put"], width=15,
                     state="readonly").grid(row=3, column=1, padx=10, pady=10)

        ttk.Button(self, text="Calculate",
                   command=self.calculate_option).grid(row=4, column=0,
                                                       columnspan=2, pady=10)

        self.result_label = ttk.Label(self, text="Results will be shown here.",
                                      justify="left")
        self.result_label.grid(row=5, column=0, columnspan=2,
                               padx=10, pady=10, sticky="w")

    def calculate_option(self):
        try:
            ticker = self.ticker_entry.get().strip().upper()
            maturity_date = self.maturity_entry.get().strip()
            strike = float(self.strike_entry.get())
            option_type = self.option_type_var.get()

            # Validate the date format early for a clear error message
            expiration = datetime.strptime(maturity_date, DATE_FORMAT)

            stock, prices = fetch_history(ticker, HISTORY_START)
            log_returns = np.log(prices / prices.shift(1)).dropna()
            params = estimate_jump_parameters(log_returns)
            dividend_yield = stock.info.get("dividendYield") or 0.0

            spot_price, calls, puts = fetch_option_chain(stock, maturity_date)
            t = (expiration - datetime.today()).days / 365.25
            if t <= 0:
                raise ValueError("Maturity date must be in the future.")

            price_fn = (kou_european_call if option_type == "call"
                        else kou_european_put)
            model_price = price_fn(
                spot_price, strike, t, RISK_FREE_RATE, dividend_yield,
                params["sigma"], params["lambda"], params["p"],
                params["eta1"], params["eta2"])

            chain = calls if option_type == "call" else puts
            match = chain.loc[chain["strike"] == strike, "lastPrice"]
            if match.empty:
                raise ValueError(f"Strike {strike} not found in the "
                                 f"{option_type} chain for {maturity_date}.")
            market_price = match.iloc[0]

            self.result_label.config(text=(
                f"Model (Kou) price: {model_price:.2f}\n"
                f"Market price:      {market_price:.2f}\n"
                f"Difference:        {model_price - market_price:+.2f}"))
        except Exception as exc:  # surface any error in the UI
            messagebox.showerror("Error", str(exc))


if __name__ == "__main__":
    app = OptionDashboard()
    app.mainloop()
