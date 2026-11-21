"""Sanity audit: runs the full pipeline on all athletes and checks numerical invariants."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dead_reckoning import InertialDeadReckoner  # noqa: E402
from src.dynamics import BodyDynamics  # noqa: E402
from src.kinematics import JointKinematics  # noqa: E402
from src.loader import DataLoader  # noqa: E402
from src.segmentation import detect_turns  # noqa: E402


def main() -> int:
    loader = DataLoader(str(ROOT / "data"))
    problems = []
    for i in range(1, 7):
        aid = f"atleta_{i:02d}"
        ath = loader.load_athlete(aid)
        stat = ath["statica"]
        for tname in sorted(t for t in ath.trials if "discesa" in t):
            tr = ath[tname]
            tag = f"{aid}/{tname}"
            turns = detect_turns(tr, stance=ath.stance)
            if len(turns) < 10:
                problems.append(f"{tag}: only {len(turns)} turns")
            kin = JointKinematics(tr, stance=ath.stance, static_trial=stat).process()
            dyn = BodyDynamics(tr, stance=ath.stance).process(
                turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
            )
            fs = next(iter(tr.sensors.values())).fs
            dr = InertialDeadReckoner(fs=fs).process(
                dyn, turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
            )
            arrays = {
                "x": dr.x_piste_m, "y": dr.y_drop_m, "z": dr.z_piste_m,
                "slip": dr.slip_angle_deg, "v": dyn.v_com_ms,
            }
            for k, a in arrays.items():
                if not np.all(np.isfinite(a)):
                    problems.append(f"{tag}: non-finite values in {k}")
                if len(a) != len(dr.time):
                    problems.append(f"{tag}: length mismatch in {k}")
            if np.any(np.diff(dr.x_piste_m) < 0):
                problems.append(f"{tag}: x_piste not monotonic")
            v = dyn.v_com_ms
            if not (5 < np.median(v) < 25):
                problems.append(f"{tag}: median speed {np.median(v):.1f} m/s implausible")
            if np.max(np.abs(dr.z_piste_m)) > 15:
                problems.append(f"{tag}: lateral |z|max {np.max(np.abs(dr.z_piste_m)):.1f} m")
            st = [t.start_time for t in turns]
            if np.any(np.diff(st) <= 0):
                problems.append(f"{tag}: turn starts not increasing")
            gt = np.array([t.gate_time for t in turns])
            gap = np.diff(gt)
            if len(gap) and gap.min() < 0.5:
                problems.append(f"{tag}: gates {gap.min():.2f}s apart")
            if kin.knee_angles_deg is None or not np.all(np.isfinite(kin.knee_angles_deg[:, 0])):
                problems.append(f"{tag}: non-finite values in kin.knee_angles_deg")
            else:
                kn = kin.knee_angles_deg[:, 0] + 22.0
                k_min = -35.0 if aid == "atleta_04" else -5.0
                if np.nanmax(kn) > 135.0 or np.nanmin(kn) < k_min:
                    problems.append(f"{tag}: ISB knee range [{np.nanmin(kn):.1f},{np.nanmax(kn):.1f}]")
                print(f"ok {tag}: turns={len(turns)} v={np.median(v)*3.6:.0f}km/h "
                      f"slip={dr.slip_rms_deg:.1f} zmax={np.max(np.abs(dr.z_piste_m)):.1f} "
                      f"knee=[{np.nanmin(kn):.1f},{np.nanmax(kn):.1f}] min_gate_gap={gap.min():.2f}s")
    print("\nPROBLEMS:" if problems else "\nNo problems.")
    for p in problems:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
