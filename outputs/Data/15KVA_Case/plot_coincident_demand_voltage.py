#!/usr/bin/env python3
"""Plot coincident demand and transformer low-side voltage for the 15 kVA case.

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

TRANSFORMER_RATING_VA = 15_000.0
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

    exceed_idx = np.flatnonzero(total_s > TRANSFORMER_RATING_VA)
    first_exceed = int(exceed_idx[0]) if exceed_idx.size > 0 else None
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
        "overload_count_sec": int(exceed_idx.size),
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
    rating_kva = TRANSFORMER_RATING_VA / 1000.0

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
        rating_kva,
        color=LIMIT_COLOR,
        linestyle="--",
        linewidth=1.3,
        label=f"Transformer rating, {rating_kva:g} kVA",
        zorder=2,
    )

    first = data["first_exceed"]
    peak = data["peak"]
    y_top = max(rating_kva + 1.5, float(total_s.max()) * 1.15)

    # Shade intervals where total demand exceeds the transformer rating (if any).
    above = total_s > rating_kva
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    for lo, hi in zip(edges[0::2], edges[1::2]):
        ax.axvspan(ts.iloc[lo], ts.iloc[min(hi, len(ts) - 1)], color=LIMIT_COLOR, alpha=0.10, zorder=1)

    if first is not None:
        ax.scatter(
            ts.iloc[first],
            total_s[first],
            s=90,
            facecolor="white",
            edgecolor=MARK_COLOR,
            linewidth=2.0,
            zorder=6,
            label=f"First > {rating_kva:g} kVA",
        )
        ax.annotate(
            f"First > {rating_kva:g} kVA\n{ts.iloc[first]:%H:%M} PDT\n{total_s[first]:.3f} kVA",
            xy=(ts.iloc[first], total_s[first]),
            xytext=(ts.iloc[first] + pd.Timedelta(hours=3.0), max(1.0, total_s[first] - 1.5)),
            textcoords="data",
            fontsize=9,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=MARK_COLOR, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MARK_COLOR, alpha=0.95),
            zorder=7,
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

    peak_offset = pd.Timedelta(hours=-2.5) if ts.iloc[peak].hour >= 12 else pd.Timedelta(hours=2.0)
    peak_ha = "right" if ts.iloc[peak].hour >= 12 else "left"
    ax.annotate(
        f"Peak {total_s[peak]:.3f} kVA\n{ts.iloc[peak]:%H:%M} PDT",
        xy=(ts.iloc[peak], total_s[peak]),
        xytext=(ts.iloc[peak] + peak_offset, min(y_top - 1.2, total_s[peak] + 1.5)),
        textcoords="data",
        fontsize=9,
        ha=peak_ha,
        va="center",
        arrowprops=dict(arrowstyle="->", color=MARK_COLOR, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=MARK_COLOR, alpha=0.95),
        zorder=7,
    )

    # Inset: show the peak / exceedance window at 1-minute resolution.
    zoom = ax.inset_axes([0.56, 0.45, 0.24, 0.34])
    zoom.plot(ts, total_s, color=TOTAL_COLOR, linewidth=1.6, zorder=3)
    zoom.axhline(rating_kva, color=LIMIT_COLOR, linestyle="--", linewidth=1.0, zorder=2)

    if first is not None:
        zoom.scatter(
            ts.iloc[first],
            total_s[first],
            s=50,
            facecolor="white",
            edgecolor=MARK_COLOR,
            linewidth=1.5,
            zorder=5,
        )
        zoom.annotate(
            f"{ts.iloc[first]:%H:%M}",
            xy=(ts.iloc[first], total_s[first]),
            xytext=(ts.iloc[first] - pd.Timedelta(minutes=1.2), total_s[first]),
            fontsize=7,
            ha="right",
            color=MARK_COLOR,
        )
        z_start = ts.iloc[first] - pd.Timedelta(minutes=4)
        z_end = ts.iloc[peak] + pd.Timedelta(minutes=5)
        zoom.set_title(f"Zoom: {rating_kva:g} kVA exceedance", fontsize=8, pad=2)
    else:
        z_start = ts.iloc[peak] - pd.Timedelta(minutes=5)
        z_end = ts.iloc[peak] + pd.Timedelta(minutes=5)
        zoom.set_title("Zoom: Peak coincident demand", fontsize=8, pad=2)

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
        f"{ts.iloc[peak]:%H:%M}",
        xy=(ts.iloc[peak], total_s[peak]),
        xytext=(ts.iloc[peak] + pd.Timedelta(minutes=0.6), total_s[peak] + 0.3),
        fontsize=7,
        ha="left",
        color=MARK_COLOR,
    )
    zoom.set_xlim(z_start, z_end)
    zoom.set_ylim(max(0.0, float(total_s[peak]) - 4.5), max(rating_kva + 0.6, float(total_s[peak]) + 1.0))
    zoom.tick_params(axis="both", labelsize=6)
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    zoom.grid(True, alpha=0.3)

    subtitle = (
        "First transformer-rating exceedance and peak load marked"
        if first is not None
        else "No overload; peak load marked"
    )
    ax.set_ylabel("Apparent power (kVA)")
    ax.set_ylim(0, y_top)
    ax.set_title(
        f"{rating_kva:g} kVA {CASE} Case: Coincident Demand of the Three Houses\n{subtitle}",
        fontsize=13,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)
    style_time_axis(ax, start, end)
    ax.set_xlabel("Time (2025-09-01, PDT)")
    save_figure(fig, f"{int(rating_kva)}kva{CASE}_coincident_demand.png")


def plot_voltage(data: dict) -> None:
    ts = data["timestamp"]
    start, end = ts.min(), ts.max()
    voltage = data["voltage"]
    v_max = data["v_max"]
    v_min = data["v_min"]
    rating_kva = TRANSFORMER_RATING_VA / 1000.0

    fig, ax = plt.subplots(figsize=(14, 6.0))

    ax.plot(ts, voltage, color="#1f77b4", linewidth=1.9, label="Transformer low-side voltage")
    ax.axhline(
        NOMINAL_VOLTAGE,
        color="#555555",
        linestyle=":",
        linewidth=1.1,
        label="Nominal 120 V",
    )

    for idx, color in ((v_max, "#2ca02c"), (v_min, "#d62728")):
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

    y_lo = min(118.35, float(voltage.min()) - 0.20)
    y_hi = max(120.15, float(voltage.max()) + 0.15)
    y_span = y_hi - y_lo

    vmax_shift = pd.Timedelta(hours=-2.0) if ts.iloc[v_max].hour >= 18 else pd.Timedelta(hours=2.0)
    vmax_ha = "right" if ts.iloc[v_max].hour >= 18 else "left"
    ax.annotate(
        f"Maximum {voltage[v_max]:.3f} V ({voltage[v_max] / NOMINAL_VOLTAGE:.4f} p.u.)\n{ts.iloc[v_max]:%H:%M} PDT",
        xy=(ts.iloc[v_max], voltage[v_max]),
        xytext=(ts.iloc[v_max] + vmax_shift, voltage[v_max] - 0.18 * y_span),
        textcoords="data",
        fontsize=9,
        ha=vmax_ha,
        va="center",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#2ca02c", alpha=0.95),
        zorder=6,
    )

    vmin_shift = pd.Timedelta(hours=2.5) if ts.iloc[v_min].hour <= 6 else pd.Timedelta(hours=-4.0)
    vmin_ha = "left" if ts.iloc[v_min].hour <= 6 else "right"
    ax.annotate(
        f"Minimum {voltage[v_min]:.3f} V ({voltage[v_min] / NOMINAL_VOLTAGE:.4f} p.u.)\n{ts.iloc[v_min]:%H:%M} PDT",
        xy=(ts.iloc[v_min], voltage[v_min]),
        xytext=(ts.iloc[v_min] + vmin_shift, voltage[v_min] + 0.25 * y_span),
        textcoords="data",
        fontsize=9,
        ha=vmin_ha,
        va="center",
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d62728", alpha=0.95),
        zorder=6,
    )

    ax.set_ylabel("Low-side voltage (V)")
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_title(
        f"{rating_kva:g} kVA {CASE} Case: Transformer Low-Side Voltage\n"
        "Maximum and minimum output voltage marked",
        fontsize=13,
    )
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    style_time_axis(ax, start, end)
    ax.set_xlabel("Time (2025-09-01, PDT)")
    save_figure(fig, f"{int(rating_kva)}kva_{CASE}_low_side_voltage.png")


def report(data: dict) -> None:
    ts = data["timestamp"]
    total_s = data["total_s"] / 1000.0
    first, peak = data["first_exceed"], data["peak"]
    tr = data["transformer"]
    rating_kva = TRANSFORMER_RATING_VA / 1000.0

    # Transformer-input apparent power (Section 4.1 loading criterion)
    p_in_col = "power_in" if "power_in" in tr.columns else "power_in_C"
    s_in_kva = tr[p_in_col].to_numpy() / 1000.0
    in_peak_idx = int(np.argmax(s_in_kva))
    in_overload_min = int(np.sum(s_in_kva > rating_kva))

    print(f"\n{rating_kva:g} kVA ({CASE}) case summary")
    print("-------------------------------")
    if first is not None:
        print(
            f"First total coincident demand > {rating_kva:g} kVA: "
            f"{ts.iloc[first]:%Y-%m-%d %H:%M} PDT, "
            f"{total_s[first]:.3f} kVA "
            f"(secondary overload duration: {data['overload_count_sec']} min)"
        )
    else:
        print(f"First total coincident demand > {rating_kva:g} kVA: None (0 min overload)")

    print(
        f"Peak total coincident demand:            "
        f"{ts.iloc[peak]:%Y-%m-%d %H:%M} PDT, "
        f"{total_s[peak]:.3f} kVA "
        f"(active {data['total_p'][peak] / 1000:.3f} kW)"
    )
    if "power_out" in tr.columns:
        print(
            f"Transformer power_out at peak:           "
            f"{tr['power_out'].iloc[peak] / 1000:.3f} kVA"
        )
    print(
        f"Peak transformer {p_in_col}:              "
        f"{s_in_kva[in_peak_idx]:.3f} kVA ({s_in_kva[in_peak_idx] / rating_kva * 100:.2f}% loading) "
        f"at {ts.iloc[in_peak_idx]:%H:%M} PDT"
    )
    print(
        f"Transformer-input overload duration:     "
        f"{in_overload_min} min (1-min discrete samples)"
    )
    print(
        f"Maximum low-side voltage:                "
        f"{data['voltage'][data['v_max']]:.3f} V ({data['voltage'][data['v_max']] / NOMINAL_VOLTAGE:.4f} p.u.) at "
        f"{ts.iloc[data['v_max']]:%H:%M} PDT"
    )
    print(
        f"Minimum low-side voltage:                "
        f"{data['voltage'][data['v_min']]:.3f} V ({data['voltage'][data['v_min']] / NOMINAL_VOLTAGE:.4f} p.u.) at "
        f"{ts.iloc[data['v_min']]:%H:%M} PDT"
    )


def main() -> None:
    data = load_data()
    plot_demand(data)
    plot_voltage(data)
    report(data)


if __name__ == "__main__":
    main()