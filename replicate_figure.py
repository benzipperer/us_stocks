"""
Replicate the FT chart: "US stocks trail rest of world by the widest margin in decades"
Shows S&P 500 minus MSCI ACWI ex USA cumulative performance for each calendar year,
plotted against trading days.

Data sources:
- S&P 500: Yahoo Finance (^GSPC)
- MSCI ACWI ex USA proxy: Yahoo Finance
  - ACWX ETF (iShares MSCI ACWI ex U.S.) for 2009-present
  - VGTSX (Vanguard Total Intl Stock Index Fund) for 1997-2008
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def download_data():
    """Download S&P 500 and international stock data."""
    print("Downloading S&P 500 data...")
    sp500 = yf.download("^GSPC", start="1996-12-01", end="2026-12-31", progress=False)

    print("Downloading ACWX data (MSCI ACWI ex USA ETF, 2008+)...")
    acwx = yf.download("ACWX", start="2007-12-01", end="2026-12-31", progress=False)

    print("Downloading VGTSX data (Vanguard Total Intl Stock, 1996+)...")
    vgtsx = yf.download("VGTSX", start="1996-12-01", end="2026-12-31", progress=False)

    return sp500, acwx, vgtsx


def compute_yearly_cumulative_returns(prices):
    """
    Compute cumulative return for each calendar year.
    Returns a dict: {year: DataFrame with columns ['trading_day', 'cum_return']}
    """
    # Use adjusted close if available, otherwise close
    if "Adj Close" in prices.columns:
        close = prices["Adj Close"]
    elif ("Adj Close", prices.columns[0][1]) in prices.columns:
        # Handle multi-level columns from yfinance
        close = prices["Adj Close"].iloc[:, 0] if isinstance(prices["Adj Close"], pd.DataFrame) else prices["Adj Close"]
    else:
        close = prices["Close"]

    # Flatten multi-level columns if needed
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    yearly_returns = {}
    years = sorted(close.index.year.unique())

    for year in years:
        year_data = close[close.index.year == year].dropna()
        if len(year_data) < 10:  # Skip years with insufficient data
            continue

        # Get the last close of the previous year as the base
        prev_year_data = close[close.index.year == year - 1]
        if len(prev_year_data) > 0:
            base_price = prev_year_data.iloc[-1]
        else:
            base_price = year_data.iloc[0]

        cum_return = (year_data / base_price - 1) * 100  # In percentage points
        trading_days = np.arange(1, len(cum_return) + 1)

        yearly_returns[year] = pd.DataFrame({
            "trading_day": trading_days,
            "cum_return": cum_return.values
        })

    return yearly_returns


def compute_intl_yearly_returns(acwx, vgtsx):
    """
    Compute yearly cumulative returns for international stocks using:
    - ACWX for 2009+ (directly tracks MSCI ACWI ex USA)
    - VGTSX for 1997-2008 (proxy: Vanguard Total International)

    Returns yearly returns directly to avoid price-level mismatches
    at the transition between data sources.
    """
    acwx_yearly = compute_yearly_cumulative_returns(acwx)
    vgtsx_yearly = compute_yearly_cumulative_returns(vgtsx)

    # Use VGTSX for years up to 2008, ACWX for 2009+
    combined = {}
    for year in sorted(set(list(acwx_yearly.keys()) + list(vgtsx_yearly.keys()))):
        if year >= 2009 and year in acwx_yearly:
            combined[year] = acwx_yearly[year]
        elif year in vgtsx_yearly:
            combined[year] = vgtsx_yearly[year]

    return combined


def create_figure(sp500_yearly, intl_yearly, highlight_year=2025):
    """
    Create the FT-style chart showing S&P 500 minus international performance
    for each calendar year.
    """
    # Compute the difference for each year
    diff_yearly = {}
    common_years = sorted(set(sp500_yearly.keys()) & set(intl_yearly.keys()))

    for year in common_years:
        sp = sp500_yearly[year]
        intl = intl_yearly[year]

        # Align on trading days (use the shorter series)
        min_days = min(len(sp), len(intl))
        diff = sp["cum_return"].values[:min_days] - intl["cum_return"].values[:min_days]
        trading_days = np.arange(1, min_days + 1)

        diff_yearly[year] = pd.DataFrame({
            "trading_day": trading_days,
            "diff": diff
        })

    # Create the figure
    fig, ax = plt.subplots(figsize=(10, 7))

    # Set background
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FFF1E5")  # FT light salmon/cream background

    # Determine the current year (partial data)
    current_year = max(diff_yearly.keys())
    special_years = {highlight_year, current_year}

    # Plot each year (grey background lines)
    for year in sorted(diff_yearly.keys()):
        data = diff_yearly[year]
        if year in special_years:
            continue  # Plot special years last
        alpha = 0.4
        color = "#B3B3B3"
        linewidth = 0.7
        ax.plot(data["trading_day"], data["diff"],
                color=color, alpha=alpha, linewidth=linewidth, zorder=1)

    # Plot current year (2026) if different from highlight year
    if current_year != highlight_year and current_year in diff_yearly:
        data = diff_yearly[current_year]
        ax.plot(data["trading_day"], data["diff"],
                color="#990F3D", linewidth=1.8, zorder=2, alpha=0.8)
        last_x = data["trading_day"].iloc[-1]
        last_y = data["diff"].iloc[-1]
        ax.annotate(str(current_year), xy=(last_x, last_y),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=9, fontweight="bold", color="#990F3D",
                    va="center")

    # Plot highlighted year on top
    if highlight_year in diff_yearly:
        data = diff_yearly[highlight_year]
        ax.plot(data["trading_day"], data["diff"],
                color="#0F5499", linewidth=2.5, zorder=3)

        # Add year label at end of line
        last_x = data["trading_day"].iloc[-1]
        last_y = data["diff"].iloc[-1]
        ax.annotate(str(highlight_year), xy=(last_x, last_y),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=11, fontweight="bold", color="#0F5499",
                    va="center")

    # Label a few notable historical years for context
    end_values = {yr: diff_yearly[yr]["diff"].iloc[-1]
                  for yr in diff_yearly
                  if yr not in special_years and len(diff_yearly[yr]) > 200}

    if end_values:
        worst_year = min(end_values, key=end_values.get)
        best_year = max(end_values, key=end_values.get)
        for year in [worst_year, best_year]:
            data = diff_yearly[year]
            last_x = data["trading_day"].iloc[-1]
            last_y = data["diff"].iloc[-1]
            ax.annotate(str(year), xy=(last_x, last_y),
                        xytext=(5, 0), textcoords="offset points",
                        fontsize=8, color="#666666", va="center")

    # Zero line
    ax.axhline(y=0, color="#333333", linewidth=0.8, linestyle="-", zorder=2)

    # Axis formatting
    ax.set_xlim(0, 265)
    ax.set_xlabel("")
    ax.set_ylabel("")

    # X-axis ticks
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.tick_params(axis="x", labelsize=10, colors="#333333")
    ax.tick_params(axis="y", labelsize=10, colors="#333333")

    # Y-axis format with percentage points
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f"))

    # Grid - horizontal only
    ax.yaxis.grid(True, color="#D4C4B0", linewidth=0.5, alpha=0.7)
    ax.xaxis.grid(False)

    # Remove spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#333333")
    ax.spines["bottom"].set_linewidth(0.8)

    # Move y-axis ticks to right side
    ax.yaxis.tick_right()

    # Title and subtitle
    fig.suptitle("US stocks trail rest of world by the widest margin in decades",
                 x=0.02, y=0.97, ha="left", fontsize=16, fontweight="bold",
                 color="#333333", fontfamily="sans-serif")
    ax.set_title("S&P 500 minus MSCI ACWI ex USA, percentage points\nperformance each calendar year",
                 loc="left", fontsize=11, color="#666666", pad=15,
                 fontfamily="sans-serif")

    # X-axis label
    ax.text(0.5, -0.08, "Trading days", transform=ax.transAxes,
            fontsize=10, color="#666666", ha="center")

    # Year range note
    full_years = [y for y in diff_yearly if len(diff_yearly[y]) > 200]
    if full_years:
        year_range = f"{min(full_years)}–{max(full_years)}"
    else:
        year_range = f"{min(diff_yearly.keys())}–{max(diff_yearly.keys())}"
    ax.text(0.02, -0.08, year_range, transform=ax.transAxes,
            fontsize=9, color="#999999", ha="left")

    # Source note
    fig.text(0.02, 0.01,
             "Source: Yahoo Finance (S&P 500, ACWX ETF/VGTSX as MSCI ACWI ex USA proxy)",
             fontsize=8, color="#999999", fontfamily="sans-serif")

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])

    return fig


def main():
    # Download data
    sp500, acwx, vgtsx = download_data()

    # Compute yearly cumulative returns
    print("Computing yearly cumulative returns...")
    sp500_yearly = compute_yearly_cumulative_returns(sp500)
    intl_yearly = compute_intl_yearly_returns(acwx, vgtsx)

    print(f"S&P 500 years: {sorted(sp500_yearly.keys())}")
    print(f"International years: {sorted(intl_yearly.keys())}")

    common_years = sorted(set(sp500_yearly.keys()) & set(intl_yearly.keys()))
    print(f"Common years: {common_years}")

    # Create and save figure
    print("Creating figure...")
    fig = create_figure(sp500_yearly, intl_yearly, highlight_year=2025)

    output_path = "us_stocks_vs_world.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Figure saved to {output_path}")

    # Also print end-of-year differences for verification
    print("\nYear-end performance differences (S&P 500 - International, pp):")
    diff_data = []
    for year in common_years:
        sp = sp500_yearly[year]
        intl = intl_yearly[year]
        min_days = min(len(sp), len(intl))
        end_diff = sp["cum_return"].values[min_days - 1] - intl["cum_return"].values[min_days - 1]
        diff_data.append({"year": year, "diff": end_diff, "days": min_days})
        print(f"  {year}: {end_diff:+.1f} pp ({min_days} trading days)")

    plt.close()


if __name__ == "__main__":
    main()
