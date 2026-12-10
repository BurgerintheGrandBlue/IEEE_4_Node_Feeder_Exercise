#!/usr/bin/env python3
"""Create shared I-Case plots and daily energy totals for the recorder CSVs.

The three household load profiles are combined into one load-profile figure and
the three household water-heater records are combined into one water-heater
demand figure.  The substation meter and neighborhood transformer are overlaid
on both figures as aggregate/reference traces.  Daily energy totals (kWh) are
printed to stdout and written to I_daily_energy.csv.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

HOUSE_COLORS = {
    1: "#1f77b4",
    2: "#ff7f0e",
    3: "#2ca02c",
}
SUBSTATION_COLOR = "#000000"
TRANSFORMER_COLOR = "#d62728"


def to_number(text):
    """Convert a GridLAB-D scalar/complex cell to a float.

    Complex values, such as "+5576.31+355.352j" or "+5589.64+3.70451d",
    are reduced to their real component.  The imaginary component is kept
    separately by :func:`read_recorder` when it is needed.
    """
    value = to_complex(text)
    return value.real if value is not None else None


def to_complex(text):
    s = str(text).strip().strip('"')
    if not s:
        return None
    # GridLAB-D complex values may use 'd' for the phase-angle suffix.
    if s.endswith("d"):
        s = s[:-1] + "j"
    try:
        return complex(s) if "j" in s else float(s)
    except ValueError:
        return None


def read_recorder(path):
    """Read a GridLAB-D recorder, keeping real and imaginary components."""
    header = None
    rows = []
    with path.open(newline="") as fh:
        for line in fh:
            if line.startswith("#"):
                if line.startswith("# timestamp"):
                    header = [h.strip() for h in line[1:].strip().split(",")]
                continue
            if line.strip():
                rows.append(next(csv.reader([line])))

    if header is None:
        header = [h.strip() for h in rows.pop(0)]

    raw = {name: [] for name in header}
    for row in rows:
        for name, cell in zip(header, row):
            raw[name].append(cell)

    df = pd.DataFrame(raw)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].str.rsplit(" ", n=1).str[0]
    )

    for name in header:
        if name == "timestamp":
            continue
        values = [to_complex(c) for c in raw[name]]
        if not all(value is not None for value in values):
            continue
        if all(isinstance(value, float) for value in values):
            df[name] = values
        else:
            df[name] = [value.real for value in values]
            df[f"{name}_imag"] = [value.imag for value in values]

    return df


def load_frames():
    """Return the household and feeder recorder data frames by key."""
    frames = {}
    for path in sorted(HERE.glob("*.csv")):
        if path.name == "I_daily_energy.csv":
            continue
        frames[path.stem] = read_recorder(path)
    return frames


def integrate_energy_kwh(df, column, scale=1.0):
    """Integrate active power (scaled to kW) over timestamp intervals to kWh."""
    if len(df) < 2:
        return 0.0

    dt_hours = df["timestamp"].diff().shift(-1).dt.total_seconds() / 3600.0
    day_end = df["timestamp"].iloc[0].normalize() + pd.Timedelta(days=1)
    if df["timestamp"].iloc[-1] >= day_end:
        # Exclude an extra 0-duration point if the recorder stops at 00:00 next day.
        dt_hours.iloc[-1] = 0.0
    else:
        dt_hours = dt_hours.ffill()

    power_kw = df[column] * scale
    return float((power_kw * dt_hours).sum())


def summarize_daily_energy(frames):
    """Calculate, print, and save daily energy totals (kWh) for all meters."""
    houses = [1, 2, 3]
    records = []

    for house in houses:
        df_load = frames[f"I_house_{house}_load_profile"]
        load_kwh = integrate_energy_kwh(df_load, "measured_real_power", 1 / 1000.0)
        records.append({"Meter": f"House {house} total load", "Energy (kWh)": load_kwh})

        df_wh = frames[f"I_house_{house}_waterheater"]
        wh_kwh = integrate_energy_kwh(df_wh, "demand", 1.0)
        records.append({"Meter": f"House {house} water heater", "Energy (kWh)": wh_kwh})

    transformer_kwh = integrate_energy_kwh(
        frames["I_neighborhood_transformer"], "power_in", 1 / 1000.0
    )
    records.append({"Meter": "Neighborhood transformer", "Energy (kWh)": transformer_kwh})

    substation_kwh = integrate_energy_kwh(
        frames["I_substation_meter"], "measured_real_power", 1 / 1000.0
    )
    records.append({"Meter": "Substation meter", "Energy (kWh)": substation_kwh})

    summary = pd.DataFrame(records)
    print("\nDaily Energy Totals:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    out = HERE / "I_daily_energy.csv"
    summary.to_csv(out, index=False, float_format="%.4f")
    print(f"wrote {out}")
    return summary


def style_axis(ax, ylabel, title, start, end):
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(start, end)
    ticks = pd.date_range(start.floor("h"), end, freq="3h")
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", rotation=45)
    ax.margins(x=0)


def save_figure(fig, name):
    fig.tight_layout()
    out = HERE / name
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_load_profiles(frames):
    houses = [1, 2, 3]
    start = min(df["timestamp"].min() for df in frames.values())
    end = max(df["timestamp"].max() for df in frames.values())

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    series = [
        ("measured_real_power", "Active power (kW)", 1 / 1000.0, "real"),
        ("measured_reactive_power", "Reactive power (kvar)", 1 / 1000.0, "imag"),
    ]

    for ax, (column, ylabel, scale, component) in zip(axes, series):
        substation = frames["I_substation_meter"]
        substation_line, = ax.plot(
            substation["timestamp"],
            substation[column] * scale,
            color=SUBSTATION_COLOR,
            linewidth=1.6,
            linestyle="--",
            alpha=0.9,
            label="Substation meter",
            zorder=1,
        )

        transformer = frames["I_neighborhood_transformer"]
        transformer_col = (
            "power_in_imag" if component == "imag" else "power_in"
        )
        transformer_line, = ax.plot(
            transformer["timestamp"],
            transformer[transformer_col] * scale,
            color=TRANSFORMER_COLOR,
            linewidth=1.2,
            linestyle=":",
            alpha=0.9,
            label="Neighborhood transformer",
            zorder=2,
        )

        house_lines = []
        for house in houses:
            df = frames[f"I_house_{house}_load_profile"]
            line, = ax.plot(
                df["timestamp"],
                df[column] * scale,
                color=HOUSE_COLORS[house],
                linewidth=1.3,
                label=f"House {house}",
                zorder=3,
            )
            house_lines.append(line)

        style_axis(ax, ylabel, ylabel.replace(" (kW)", "").replace(" (kvar)", ""),
                   start, end)
        ax.legend(
            handles=house_lines + [substation_line, transformer_line],
            loc="upper left",
            ncol=5,
            fontsize=8,
            frameon=True,
        )

    axes[-1].set_xlabel("Time (2025-09-01, PDT)")
    fig.suptitle("I-Case Household Load Profiles and Feeder Totals", fontsize=14)
    save_figure(fig, "I_load_profile.png")


def plot_waterheater_demand(frames):
    houses = [1, 2, 3]
    start = min(df["timestamp"].min() for df in frames.values())
    end = max(df["timestamp"].max() for df in frames.values())

    fig, ax = plt.subplots(figsize=(13, 5))

    substation = frames["I_substation_meter"]
    substation_line, = ax.plot(
        substation["timestamp"],
        substation["measured_real_power"] / 1000.0,
        color=SUBSTATION_COLOR,
        linewidth=1.6,
        linestyle="--",
        alpha=0.9,
        label="Substation meter (total active power)",
        zorder=1,
    )

    transformer = frames["I_neighborhood_transformer"]
    transformer_line, = ax.plot(
        transformer["timestamp"],
        transformer["power_in"] / 1000.0,
        color=TRANSFORMER_COLOR,
        linewidth=1.2,
        linestyle=":",
        alpha=0.9,
        label="Neighborhood transformer (total active power)",
        zorder=2,
    )

    house_lines = []
    for house in houses:
        df = frames[f"I_house_{house}_waterheater"]
        # Water-heater demand is recorded in kW.
        line, = ax.plot(
            df["timestamp"],
            df["demand"],
            color=HOUSE_COLORS[house],
            linewidth=1.5,
            label=f"House {house} water heater",
            zorder=3,
        )
        house_lines.append(line)

    style_axis(
        ax,
        "Demand (kW)",
        "I-Case Water-Heater Demand with Feeder Totals",
        start,
        end,
    )
    ax.set_xlabel("Time (2025-09-01, PDT)")
    ax.legend(
        handles=house_lines + [substation_line, transformer_line],
        loc="upper left",
        ncol=3,
        fontsize=9,
        frameon=True,
    )
    save_figure(fig, "I_waterheater_demand.png")


def main():
    frames = load_frames()
    plot_load_profiles(frames)
    plot_waterheater_demand(frames)
    summarize_daily_energy(frames)


if __name__ == "__main__":
    main()