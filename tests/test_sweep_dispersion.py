"""sweep_dispersion pairs steps with voltages and survives a failed step."""

import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "sweep_dispersion", Path(__file__).parents[1] / "scripts" / "sweep_dispersion.py"
)
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)


def test_pairs_voltages_and_skips_failures(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "sweep.h5", "w") as f:
        f.create_dataset("voltages", data=[0.0, 1.0, 2.0, 3.0])
    # Created out of order to check that steps are sorted by timestamp.
    for name in ["20261215-100003_ring", "20261215-100001_ring", "20261215-100002_ring"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "scan.h5").touch()

    def fake(h5_path, sweep=0):
        n = int(Path(h5_path).parent.name[14])  # 1, 2, 3 = step order
        if n == 2:
            raise ValueError("no resonances")
        return {"d1_hz": 100e9 + n, "d2_hz": 1e3 * n, "rms_hz": 1e6,
                "n_kept": 10, "mu": None, "f0_hz": None,
                "amx": [{"mu": -3, "lambda_nm": 1550.0 + n, "deviation_hz": -40e6},
                        {"mu": 5, "lambda_nm": 1540.0, "deviation_hz": 10e6}]}

    monkeypatch.setattr(sd.dispersion, "dispersion_of", fake)
    assert sd.main([str(tmp_path)]) == 1  # one step failed

    with open(tmp_path / "dispersion_vs_voltage.csv") as f:
        rows = list(csv.DictReader(f))
    assert [(r["voltage_v"], r["d2_khz"], r["run"][:15]) for r in rows] == [
        ("0.0", "1.0", "20261215-100001"),
        ("2.0", "3.0", "20261215-100003"),
    ]
    assert rows[0]["amx_mu"] == "-3 5"
    assert rows[0]["amx_nm"] == "1551.0000 1540.0000"
    assert rows[0]["amx_dev_mhz"] == "-40.00 +10.00"
    assert "amx" not in rows[0]
    assert (tmp_path / "dispersion_vs_voltage.png").exists()
    assert np.isclose(float(rows[1]["d1_ghz"]), 100.0)
