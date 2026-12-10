#!/usr/bin/env python3
"""Cross-case plots and daily energy totals for the P, Z, I, and ZIP load-model runs.

Produces three figures and a daily energy summary CSV in ./comparison_plots:

1. Coincident demand (sum of the three house real-power records) for each case,
   plus the difference of each case from the ZIP case.
2. The lowest instantaneous house voltage (minimum across the three houses)
   for each case.
3. The difference between the real power out of the substation transformer
   (measured at the substation meter) and the sum of the three house loads.
4. Daily energy totals (kWh) for each house, total house load, substation
   output, feeder losses, and differences relative to the ZIP case.
"""

import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "comparison_plots"

CASES = {
    "P":   {"folder": HERE / "P_Case",   "prefix": "P",   "color": "#1f77b4", "ls": "-"},
    "Z":   {"folder": HERE / "Z_case",   "prefix": "Z",   "color": "#ff7f0e", "ls": "--"},
    "I":   {"folder": HERE / "I_Case",   "prefix": "I",   "color": "#2ca02c", "ls": "-."},
    "ZIP": {"folder": HERE / "ZIP_Case", "prefix": "ZIP", "color": "#d62728", "ls": ":"},
}

# GridLAB-D writes polar complex values as "<magnitude><sign><angle>d".
POLAR_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"([+-](?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)d$"
)


def magnitude(text):
    """Return the magnitude of a GridLAB-D scalar or complex cell."""
    s = str(text).strip()
    match = POLAR_RE.match(s)
    if match:
        # Polar form: magnitude + angle(degrees).  The magnitude is group 1.
        return float(match.group(1))
    if s.endswith("j"):
        return abs(complex(s))
    return float(s)


def read_recorder(path):
    """Read a GridLAB-D recorder CSV, returning magnitudes for complex cells."""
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


def load_case(case):
    """Load and derive the comparison quantities for one case."""
    info = CASES[case]
    folder, prefix = info["folder"], info["prefix"]

    house_power = []
    house_reactive_power = []
    house_apparent_power = []
    house_voltage = []
    timestamps = None
    for house in (1, 2, 3):
        df = read_recorder(folder / f"{prefix}_house_{house}_load_profile.csv")
        if timestamps is None:
            timestamps = df["timestamp"]
        real = df["measured_real_power"].to_numpy()
        reactive = df["measured_reactive_power"].to_numpy()
        house_power.append(real)
        house_reactive_power.append(reactive)
        house_apparent_power.append(np.hypot(real, reactive))
        # Each triplex meter reports both 120 V legs; use the lower leg, then
        # compare across houses below.
        house_voltage.append(
            np.minimum(
                df["measured_voltage_1"].to_numpy(),
                df["measured_voltage_2"].to_numpy(),
            )
        )

    substation = read_recorder(folder / f"{prefix}_substation_meter.csv")
    substation_real = substation["measured_real_power"].to_numpy()
    substation_reactive = substation["measured_reactive_power"].to_numpy()

    return {
        "timestamp": timestamps,
        "house_powers": house_power,
        "total_power": np.sum(house_power, axis=0),
        "total_reactive_power": np.sum(house_reactive_power, axis=0),
        # Arithmetic sum of the three per-house apparent-power magnitudes.
        "total_house_apparent_power": np.sum(house_apparent_power, axis=0),
        "lowest_voltage": np.min(house_voltage, axis=0),
        "substation_power": substation_real,
        "substation_reactive_power": substation_reactive,
        "substation_apparent_power": np.hypot(
            substation_real, substation_reactive
        ),
    }


def integrate_energy_kwh(timestamps, power_watts):
    """Integrate active power (in W) over timestamp intervals to kWh."""
    if len(timestamps) < 2:
        return 0.0

    dt_hours = timestamps.diff().shift(-1).dt.total_seconds() / 3600.0
    day_end = timestamps.iloc[0].normalize() + pd.Timedelta(days=1)
    if timestamps.iloc[-1] >= day_end:
        # Exclude a 0-duration trailing boundary row at 00:00 the next day.
        dt_hours.iloc[-1] = 0.0
    else:
        dt_hours = dt_hours.ffill()

    power_kw = np.asarray(power_watts) / 1000.0
    return float(np.sum(power_kw * dt_hours.to_numpy()))


def summarize_daily_energy(data):
    """Calculate, print, and save daily energy totals (kWh) across all cases."""
    rows = []
    for case in CASES:
        ts = data[case]["timestamp"]
        h1_kwh, h2_kwh, h3_kwh = [
            integrate_energy_kwh(ts, p) for p in data[case]["house_powers"]
        ]
        total_houses_kwh = integrate_energy_kwh(ts, data[case]["total_power"])
        substation_kwh = integrate_energy_kwh(ts, data[case]["substation_power"])
        losses_kwh = substation_kwh - total_houses_kwh

        rows.append(
            {
                "Case": case,
                "House 1 (kWh)": h1_kwh,
                "House 2 (kWh)": h2_kwh,
                "House 3 (kWh)": h3_kwh,
                "Total Houses (kWh)": total_houses_kwh,
                "Substation (kWh)": substation_kwh,
                "Feeder Losses (kWh)": losses_kwh,
            }
        )

    summary = pd.DataFrame(rows)
    zip_row = summary.loc[summary["Case"] == "ZIP"].iloc[0]
    summary["Houses vs ZIP (kWh)"] = (
        summary["Total Houses (kWh)"] - zip_row["Total Houses (kWh)"]
    )
    summary["Substation vs ZIP (kWh)"] = (
        summary["Substation (kWh)"] - zip_row["Substation (kWh)"]
    )

    print("\nDaily Energy Summary (kWh):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    out = OUTDIR / "daily_energy_comparison.csv"
    summary.to_csv(out, index=False, float_format="%.4f")
    print(f"wrote {out}")
    return summary


def style_time_axis(ax, start, end, show_xlabel=True):
    ax.set_xlim(start, end)
    ax.grid(True, alpha=0.3)
    ticks = pd.date_range(start.floor("h"), end, freq="3h")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", rotation=45)
    ax.margins(x=0)
    if show_xlabel:
        ax.set_xlabel("Time (2025-09-01, PDT)")


def save_figure(fig, name):
    fig.tight_layout()
    out = OUTDIR / name
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_coincident_demand(data):
    """Total coincident demand for all cases and differences from ZIP."""
    start = data["P"]["timestamp"].min()
    end = data["P"]["timestamp"].max()

    fig, (ax, ax_diff) = plt.subplots(
        2,
        1,
        figsize=(13, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    for case, info in CASES.items():
        total_kw = data[case]["total_power"] / 1000.0
        ax.plot(
            data[case]["timestamp"],
            total_kw,
            color=info["color"],
            linestyle=info["ls"],
            linewidth=1.7,
            label=f"{case} (peak {total_kw.max():.3f} kW)",
        )

    ax.set_ylabel("Coincident active demand (kW)")
    ax.set_title(
        "Coincident Demand Comparison: P, Z, I, and ZIP Load Models",
        fontsize=13,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)
    ax.grid(True, alpha=0.3)

    reference = data["ZIP"]["total_power"]
    for case in ("P", "Z", "I"):
        info = CASES[case]
        ax_diff.plot(
            data[case]["timestamp"],
            data[case]["total_power"] - reference,
            color=info["color"],
            linestyle=info["ls"],
            linewidth=1.5,
            label=f"{case} \u2212 ZIP",
        )
    ax_diff.axhline(0.0, color=CASES["ZIP"]["color"], linewidth=1.0)
    ax_diff.set_ylabel("Difference (W)")
    ax_diff.set_title("Coincident Demand Difference Relative to the ZIP Case", fontsize=11)
    ax_diff.legend(loc="upper left", ncol=3, fontsize=9, frameon=True)
    ax_diff.grid(True, alpha=0.3)

    style_time_axis(ax_diff, start, end)
    save_figure(fig, "coincident_demand_comparison.png")


def plot_lowest_voltage(data):
    """Lowest instantaneous house voltage in each case."""
    start = data["P"]["timestamp"].min()
    end = data["P"]["timestamp"].max()

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for case, info in CASES.items():
        voltage = data[case]["lowest_voltage"]
        ax.plot(
            data[case]["timestamp"],
            voltage,
            color=info["color"],
            linestyle=info["ls"],
            linewidth=1.8,
            label=f"{case} (min {voltage.min():.3f} V)",
        )
    ax.set_ylabel("Lowest instantaneous voltage (V)")
    ax.set_title(
        "Lowest Instantaneous House Voltage Across the Three Houses",
        fontsize=13,
    )
    ax.set_ylim(119.88, 120.09)
    ax.legend(loc="lower left", ncol=4, fontsize=9, frameon=True)
    ax.grid(True, alpha=0.3)
    style_time_axis(ax, start, end)
    save_figure(fig, "lowest_house_voltage.png")


def plot_substation_minus_loads(data):
    """Difference between substation-transformer output and house load sum."""
    start = data["P"]["timestamp"].min()
    end = data["P"]["timestamp"].max()

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for case, info in CASES.items():
        loss = data[case]["substation_power"] - data[case]["total_power"]
        ax.plot(
            data[case]["timestamp"],
            loss,
            color=info["color"],
            linestyle=info["ls"],
            linewidth=1.5,
            label=f"{case} (mean {loss.mean():.1f} W, max {loss.max():.1f} W)",
        )

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.set_ylabel("Substation output \u2212 sum of house loads (W)")
    ax.set_title(
        "Difference Between Substation Transformer Output and the Sum of House Loads "
        "(positive values are feeder losses)",
        fontsize=13,
    )
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)
    ax.grid(True, alpha=0.3)
    style_time_axis(ax, start, end)
    save_figure(fig, "substation_minus_house_loads.png")


def plot_power_summary(data, p_key, q_key, s_key, suptitle, filename, s_title):
    """Plot active, reactive, and apparent power in a three-panel figure."""
    start = data["P"]["timestamp"].min()
    end = data["P"]["timestamp"].max()

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    panels = [
        (p_key, "Active power, P (kW)", "kW"),
        (q_key, "Reactive power, Q (kvar)", "kvar"),
        (s_key, s_title, "kVA"),
    ]

    for ax, (key, title, unit) in zip(axes, panels):
        for case, info in CASES.items():
            values = data[case][key] / 1000.0
            ax.plot(
                data[case]["timestamp"],
                values,
                color=info["color"],
                linestyle=info["ls"],
                linewidth=1.6,
                label=f"{case} (peak {values.max():.2f} {unit})",
            )
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=True)
        ax.grid(True, alpha=0.3)
        ax.margins(x=0)

    fig.suptitle(suptitle, fontsize=14)
    style_time_axis(axes[-1], start, end)
    save_figure(fig, filename)


def plot_total_complex_power(data):
    """Total complex power drawn at the substation, S = P + jQ."""
    plot_power_summary(
        data,
        "substation_power",
        "substation_reactive_power",
        "substation_apparent_power",
        "Total Complex Power Drawn at the Substation Transformer",
        "total_complex_power.png",
        "Apparent power, |S| = |P + jQ| (kVA)",
    )


def plot_house_apparent_power_sum(data):
    """Arithmetic sum of the three houses' apparent-power magnitudes."""
    plot_power_summary(
        data,
        "total_power",
        "total_reactive_power",
        "total_house_apparent_power",
        "Sum of the Three Houses' Apparent Power Data",
        "house_apparent_power_sum.png",
        "Sum of house apparent powers, \u03a3|S_house| (kVA)",
    )


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    data = {case: load_case(case) for case in CASES}
    plot_coincident_demand(data)
    plot_lowest_voltage(data)
    plot_substation_minus_loads(data)
    plot_total_complex_power(data)
    plot_house_apparent_power_sum(data)
    summarize_daily_energy(data)


if __name__ == "__main__":
    main()