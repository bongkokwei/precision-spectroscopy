"""D1 and D2 at every step of a heater sweep.

Needs the sweep to have kept its per-step scans (heater.save_all_scans: true).
heater_sweep.py already ran the ruler fit on each one, so this only does
dispersion.dispersion_of per step. The fit settings come from
process.dispersion in <sweep_dir>/config.yaml, and every step reads that same
file, so change a setting there and run this again.

Writes dispersion_vs_voltage.csv and dispersion_vs_voltage.png into the sweep
folder. Pass --plots to also write each step's D_int plot beside its scan.h5.

Usage:
    python scripts/sweep_dispersion.py data/20261215-101500_heater_sweep
    python scripts/sweep_dispersion.py data/20261215-101500_heater_sweep --plots
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

from spectro import dispersion

# amx_* hold every candidate, strongest first, space-separated. amx_mu is
# relative to the resonance nearest ref_nm, which can move once the heater tunes
# past FSR/2, so compare AMXs across voltages by amx_nm, not by mu.
FIELDS = ["voltage_v", "d1_ghz", "d2_khz", "rms_mhz", "n_kept", "n_amx",
          "amx_mu", "amx_nm", "amx_dev_mhz", "run"]


def step_scans(sweep_dir: Path) -> tuple[np.ndarray, list[Path]]:
    """Heater voltages and the matching per-step scan.h5 files, in step order.

    The run folders are named <timestamp>_<dut>, so sorting by name puts them in
    the order they were taken. Step i used voltages[i]: a failed acquisition
    stops the whole sweep, and a step whose fit fails still leaves its folder.
    """
    with h5py.File(sweep_dir / "sweep.h5", "r") as f:
        voltages = f["voltages"][()]
    scans = sorted(sweep_dir.glob("*/scan.h5"), key=lambda p: p.parent.name)
    if len(scans) > len(voltages):
        raise ValueError(
            f"{len(scans)} scans but only {len(voltages)} voltages in {sweep_dir}; "
            "remove any extra run folders"
        )
    return voltages[: len(scans)], scans


def row_for(v: float, h5_path: Path, plots: bool) -> dict:
    d = dispersion.dispersion_of(h5_path)
    if plots:
        dispersion.plot_dispersion(
            d["mu"], d["f0_hz"], d, h5_path.with_name(f"{h5_path.stem}_dispersion_0.png")
        )
    return {
        "voltage_v": v,
        "d1_ghz": d["d1_hz"] / 1e9,
        "d2_khz": d["d2_hz"] / 1e3,
        "rms_mhz": d["rms_hz"] / 1e6,
        "n_kept": d["n_kept"],
        "n_amx": len(d["amx"]),
        "amx_mu": " ".join(str(a["mu"]) for a in d["amx"]),
        "amx_nm": " ".join(f"{a['lambda_nm']:.4f}" for a in d["amx"]),
        "amx_dev_mhz": " ".join(f"{a['deviation_hz'] / 1e6:+.2f}" for a in d["amx"]),
        "run": h5_path.parent.name,
        "amx": d["amx"],  # for the plot only; not a CSV column
    }


def plot_vs_voltage(rows: list[dict], out_path: Path) -> Path:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = [r["voltage_v"] for r in rows]
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(6, 8))
    ax1.plot(v, [r["d1_ghz"] for r in rows], "o-", ms=3, lw=0.8)
    ax1.set_ylabel("D1/2π (GHz)")
    ax2.plot(v, [r["d2_khz"] for r in rows], "o-", ms=3, lw=0.8)
    ax2.set_ylabel("D2/2π (kHz)")

    # Every AMX candidate: area ∝ |deviation|, colour = sign of the shift.
    amx = [(r["voltage_v"], a["lambda_nm"], a["deviation_hz"] / 1e6)
           for r in rows for a in r["amx"]]
    if amx:
        av, nm, dev = np.array(amx).T
        lim = np.abs(dev).max()
        sc = ax3.scatter(av, nm, s=4 + 30 * np.abs(dev) / lim, c=dev,
                         cmap="coolwarm", vmin=-lim, vmax=lim, edgecolors="k", linewidths=0.3)
        # Inset, not ax=ax3: stealing width from ax3 would misalign the shared x axis.
        # Starts at 1.20 to clear the THz axis on the right.
        fig.colorbar(sc, cax=ax3.inset_axes([1.20, 0, 0.03, 1]),
                     label="Deviation from fit (MHz)")
    else:
        ax3.text(0.5, 0.5, "no AMX candidates", ha="center", va="center",
                 transform=ax3.transAxes)
    ax3.set_ylabel("AMX wavelength (nm)")
    def nm_thz(x):  # nm <-> THz, its own inverse
        with np.errstate(divide="ignore"):  # matplotlib probes x=0
            return dispersion.C_M_S / 1e3 / np.asarray(x, dtype=float)

    ax3.secondary_yaxis("right", functions=(nm_thz, nm_thz)).set_ylabel("Frequency (THz)")
    ax3.set_xlabel("Heater voltage (V)")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep_dir", type=Path, help="folder written by heater_sweep.py")
    parser.add_argument("--plots", action="store_true",
                        help="also write each step's D_int diagnostic plot")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-8s %(message)s")

    voltages, scans = step_scans(args.sweep_dir)
    if not scans:
        print(f"no per-step scan.h5 under {args.sweep_dir} "
              "(was save_all_scans false?)", file=sys.stderr)
        return 2

    rows, failed = [], 0
    for v, h5_path in zip(voltages, scans):
        try:
            r = row_for(float(v), h5_path, args.plots)
        except Exception as exc:  # noqa: BLE001 -- one bad step must not lose the rest
            print(f"{v:7.3f} V  {h5_path.parent.name}: FAILED -- {exc}")
            failed += 1
            continue
        rows.append(r)
        print(f"{v:7.3f} V  D1 {r['d1_ghz']:.4f} GHz  D2 {r['d2_khz']:7.1f} kHz  "
              f"RMS {r['rms_mhz']:.2f} MHz  n={r['n_kept']}  AMX {r['n_amx']}")

    csv_path = args.sweep_dir / "dispersion_vs_voltage.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}")
    if rows:
        print(f"wrote {plot_vs_voltage(rows, args.sweep_dir / 'dispersion_vs_voltage.png')}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
