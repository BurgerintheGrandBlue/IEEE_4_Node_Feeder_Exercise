#!/usr/bin/env python3
"""Plot coincident demand and transformer low-side voltage for the 10 kVA case.

The three house recorders report complex power.  Per-house apparent power is
|S_i| = sqrt(P_i^2 + Q_i^2), and the total coincident demand is the magnitude
of the complex sum, |sum(P_i) + j sum(Q_i)|.  This is the load seen on the
transformer secondary (the recorder's power_out is the same quantity plus a
small amount of transformer loss).

The transformer recorder does not log voltage directly, so the low-side
voltage is taken from the three triplex-meter voltage recorders.  All three
houses report identical voltages in this run.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
CASE = "P"
HOUSE_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}
TOTAL_COLOR = "#111111"
LIMIT_COLOR = "#d62728"
MARK_COLOR = "#9467bd"

TRANSFORMER_RATING_VA = 10_000.0
NOMINAL_VOLTAGE = 120.0

# GridLAB-D writes polar complex values as "<magnitude><sign><angle>d".
POLAR_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"([+-](?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)d$"
)


def magnitude(text: str) -> float:
    """Return the magnitude of a GridLAB-D scalar or complex cell."""
    s = str(text).strip()
    match = POLAR_RE.match(s)
    if match:
        return float(match.group(1))
    if s.endswith("j"):
        return abs(complex(s))
    return float(s)


def read_recorder(path: Path) -> pd.DataFrame:
    """Read a GridLAB-D recorder CSV, converting complex cells to magnitudes."""
    lines = path.read_text().splitlines()
    header_line = next(line for line in lines if line.startswith("# timestamp"))
    columns = [c.strip() for c in header_line[1:].split(",")]
    data_lines = [line for line in lines if line.strip() and not line.startswith("#")]

    df = pd.read_csv(
        io.StringIO("\n".join([",".join(columns)] + data_lines)),
        skipinitialspace=True,
    )
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].str.rsplit(" ", n=1).str[0]
    )
    for column in columns:
        if column != "timestamp":
            df[column] = df[column].map(magnitude)
    return df


def load_data() -> dict:
    houses = [read_recorder(HERE / f"{CASE}_house_{i}_load_profile.csv") for i in (1, 2, 3)]
    transformer = read_recorder(HERE / f"{CASE}_neighborhood_transformer.csv")

    total_p = np.sum([h["measured_real_power"].to_numpy() for h in houses], axis=0)
    total_q = np.sum([h["measured_reactive_power"].to_numpy() for h in houses], axis=0)
    total_s = np.hypot(total_p, total_q)

    first_exceed = int(np.flatnonzero(total_s > TRANSFORMER_RATING_VA)[0])
    peak = int(np.argmax(total_s))

    # All three houses report identical voltage; use house 1's leg 1.
    voltage = houses[0]["measured_voltage_1"].to_numpy()
    v_max = int(np.argmax(voltage))
    v_min = int(np.argmin(voltage))

    return {
        "timestamp": houses[0]["timestamp"],
        "houses": houses,
        "total_p": total_p,
        "total_s": total_s,
        "first_exceed": first_exceed,
        "peak": peak,
        "voltage": voltage,
        "v_max": v_max,
        "v_min": v_min,
        "transformer": transformer,
    }


def style_time_axis(ax: plt.Axes, start, end) -> None:
    ax.set_xlim(start, end)
    ax.grid(True, alpha=0.3)
    ticks = pd.date_range(start.floor("h"), end, freq="3h")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", rotation=45)
    ax.margins(x=0)


def save_figure(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    out = HERE / name
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")


def plot_demand(data: dict) -> None:
    ts = data["timestamp"]
    start, end = ts.min(), ts.max()

    fig, ax = plt.subplots(figsize=(14, 6.5))

    for i, house in enumerate(data["houses"], start=1):
        s_house = np.hypot(
            house["measured_real_power"].to_numpy(),
            house["measured_reactive_power"].to_numpy(),
        ) / 1000.0
        ax.plot(
            ts,
            s_house,
            color=HOUSE_COLORS[i],
            linewidth=1.4,
            label=f"House {i}",
            zorder=3,
        )

    total_s = data["total_s"] / 1000.0
    ax.plot(
        ts,
        total_s,
        color=TOTAL_COLOR,
        linewidth=2.3,
        label="Total coincident demand (houses)",
        zorder=4,
    )
    ax.axhline(
        TRANSFORMER_RATING_VA / 1000.0,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.3,
        label="Transformer rating, 10 kVA",
        zorder=2,
    )

    first = data["first_exceed"]
    peak = data["peak"]

    # Shade the two intervals where the total exceeds the transformer rating.
    above = total_s > TRANSFORMER_RATING_VA / 1000.0
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    for lo, hi in zip(edges[0::2], edges[1::2]):
        ax.axvspan(ts.iloc[lo], ts.iloc[min(hi, len(ts) - 1)], color=LIMIT_COLOR, alpha=0.10, zorder=1)

    ax.scatter(
        ts.iloc[first],
        total_s[first],
        s=90,
        facecolor="white",
        edgecolor=MARK_COLOR,
        linewidth=2.0,
        zorder=6,
        label="First > 10 kVA",
    )
    ax.scatter(
        ts.iloc[peak],
        total_s[peak],
        marker="*",
        s=240,
        color=MARK_COLOR,
        edgecolor="black",
        linewidth=0.5,
        zorder=6,
        label="Peak load",
    )

    # Offset the two annotations so they do not sit on top of each other.
    ax.annotate(
        f"First > 10 kVA\n{ts.iloc[first]:%H:%M} PDT\n{total_s[first]:.3f} kVA",
        xy=(ts.iloc[first], total_s[first]),
        xytext=(ts.iloc[first] + pd.Timedelta(hours=3.0), 9.35),
        textcoords="data",
        fontsize=9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=MARK_COLOR, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MARK_COLOR, alpha=0.95),
        zorder=7,
    )
    ax.annotate(
        f"Peak {total_s[peak]:.3f} kVA\n{ts.iloc[peak]:%H:%M} PDT",
        xy=(ts.iloc[peak], total_s[peak]),
        xytext=(ts.iloc[peak] + pd.Timedelta(hours=7.5), 11.85),
        textcoords="data",
        fontsize=9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=MARK_COLOR, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MARK_COLOR, alpha=0.95),
        zorder=7,
    )

    # Inset: the full-day axis is too coarse to separate the 06:32 and 06:34
    # markers, so show the exceedance event at minute resolution.
    zoom = ax.inset_axes([0.54, 0.55, 0.23, 0.31])
    zoom.plot(ts, total_s, color=TOTAL_COLOR, linewidth=1.6, zorder=3)
    zoom.axhline(
        TRANSFORMER_RATING_VA / 1000.0,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.0,
        zorder=2,
    )
    zoom.scatter(
        ts.iloc[first],
        total_s[first],
        s=50,
        facecolor="white",
        edgecolor=MARK_COLOR,
        linewidth=1.5,
        zorder=5,
    )
    zoom.scatter(
        ts.iloc[peak],
        total_s[peak],
        marker="*",
        s=120,
        color=MARK_COLOR,
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
    )
    zoom.annotate(
        f"{ts.iloc[first]:%H:%M}",
        xy=(ts.iloc[first], total_s[first]),
        xytext=(ts.iloc[first] - pd.Timedelta(minutes=1.2), 10.45),
        fontsize=7,
        ha="right",
        color=MARK_COLOR,
    )
    zoom.annotate(
        f"{ts.iloc[peak]:%H:%M}",
        xy=(ts.iloc[peak], total_s[peak]),
        xytext=(ts.iloc[peak] + pd.Timedelta(minutes=0.6), 11.58),
        fontsize=7,
        ha="left",
        color=MARK_COLOR,
    )
    zoom.set_xlim(ts.iloc[first] - pd.Timedelta(minutes=4), ts.iloc[peak] + pd.Timedelta(minutes=5))
    zoom.set_ylim(6.8, 11.85)
    zoom.set_title("Zoom: 10 kVA exceedance", fontsize=8, pad=2)
    zoom.tick_params(axis="both", labelsize=6)
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    zoom.grid(True, alpha=0.3)

    ax.set_ylabel("Apparent power (kVA)")
    ax.set_ylim(0, 13.0)
    ax.set_title(
        "10 kVA P Case: Coincident Demand of the Three Houses\n"
        "First transformer-rating exceedance and peak load marked",
        fontsize=13,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)
    style_time_axis(ax, start, end)
    ax.set_xlabel("Time (2025-09-01, PDT)")
    save_figure(fig, "10kvaP_coincident_demand.png")


def plot_voltage(data: dict) -> None:
    ts = data["timestamp"]
    start, end = ts.min(), ts.max()
    voltage = data["voltage"]
    v_max = data["v_max"]
    v_min = data["v_min"]

    fig, ax = plt.subplots(figsize=(14, 6.0))

    ax.plot(ts, voltage, color="#1f77b4", linewidth=1.9, label="Transformer low-side voltage")
    ax.axhline(
        NOMINAL_VOLTAGE,
        color="#555555",
        linestyle=":",
        linewidth=1.1,
        label="Nominal 120 V",
    )

    for idx, color, label in (
        (v_max, "#2ca02c", "Maximum"),
        (v_min, "#d62728", "Minimum"),
    ):
        ax.scatter(
            ts.iloc[idx],
            voltage[idx],
            s=80,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )
        ax.axvline(ts.iloc[idx], color=color, linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)

    ax.annotate(
        f"Maximum {voltage[v_max]:.3f} V\n{ts.iloc[v_max]:%H:%M} PDT",
        xy=(ts.iloc[v_max], voltage[v_max]),
        xytext=(ts.iloc[v_max] + pd.Timedelta(hours=2.0), 119.62),
        textcoords="data",
        fontsize=9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#2ca02c", alpha=0.95),
        zorder=6,
    )
    ax.annotate(
        f"Minimum {voltage[v_min]:.3f} V\n{ts.iloc[v_min]:%H:%M} PDT",
        xy=(ts.iloc[v_min], voltage[v_min]),
        xytext=(ts.iloc[v_min] - pd.Timedelta(hours=4.0), 119.02),
        textcoords="data",
        fontsize=9,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d62728", alpha=0.95),
        zorder=6,
    )

    ax.set_ylabel("Low-side voltage (V)")
    ax.set_ylim(118.35, 120.02)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_title(
        "10 kVA P Case: Transformer Low-Side Voltage\n"
        "Maximum and minimum output voltage marked",
        fontsize=13,
    )
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    style_time_axis(ax, start, end)
    ax.set_xlabel("Time (2025-09-01, PDT)")
    save_figure(fig, "10kvaP_low_side_voltage.png")


def report(data: dict) -> None:
    ts = data["timestamp"]
    total_s = data["total_s"] / 1000.0
    first, peak = data["first_exceed"], data["peak"]
    tr = data["transformer"]

    print("\n10 kVA case summary")
    print("-------------------")
    print(
        f"First total coincident demand > 10 kVA: "
        f"{ts.iloc[first]:%Y-%m-%d %H:%M} PDT, "
        f"{total_s[first]:.3f} kVA"
    )
    print(
        f"Peak total coincident demand:            "
        f"{ts.iloc[peak]:%Y-%m-%d %H:%M} PDT, "
        f"{total_s[peak]:.3f} kVA "
        f"(active {data['total_p'][peak] / 1000:.3f} kW)"
    )
    print(
        f"Transformer power_out at peak:           "
        f"{tr['power_out'].iloc[peak] / 1000:.3f} kVA"
    )
    print(
        f"Transformer power_in at peak:            "
        f"{tr['power_in'].iloc[peak] / 1000:.3f} kVA"
    )
    print(
        f"Maximum low-side voltage:                "
        f"{data['voltage'][data['v_max']]:.3f} V at "
        f"{ts.iloc[data['v_max']]:%H:%M} PDT"
    )
    print(
        f"Minimum low-side voltage:                "
        f"{data['voltage'][data['v_min']]:.3f} V at "
        f"{ts.iloc[data['v_min']]:%H:%M} PDT"
    )


def main() -> None:
    data = load_data()
    plot_demand(data)
    plot_voltage(data)
    report(data)


if __name__ == "__main__":
    main()
