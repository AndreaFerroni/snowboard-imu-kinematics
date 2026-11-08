"""
Quick CLI script to inspect loaded Athlete metadata and sensor array shapes.
"""
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.loader import DataLoader


def print_athlete_summary(athlete):
    lead_leg = "left" if athlete.stance == "regular" else "right"
    print(f"Athlete : {athlete.athlete_id} ({athlete.category})")
    print(f"Stance  : {athlete.stance} (leading leg: {lead_leg})")
    print(f"Biom.   : {athlete.height_m} m, {athlete.weight_kg} kg, {athlete.age_years} yrs, sex={athlete.sex}")
    print(f"Trials  : {len(athlete)} loaded ({', '.join(athlete.names)})")
    print("-" * 65)

    for t_name in athlete.names:
        trial = athlete[t_name]
        sensors = list(trial.sensors.values())
        dur_str = f"{sensors[0].duration:.2f}s" if sensors else "0s"
        fs_str = f"{sensors[0].fs:.0f} Hz" if sensors else "?"

        print(f"\n[{t_name}] ({dur_str} @ {fs_str})")
        for seg_name, sensor in trial.sensors.items():
            print(
                f"  - {seg_name:<10} | acc: {str(sensor.acc.shape):<12} "
                f"| gyr: {str(sensor.gyr.shape):<12} | quat: {str(sensor.quat.shape):<12}"
            )


if __name__ == "__main__":
    data_dir = os.path.join(project_root, "data")
    loader = DataLoader(data_dir)
    athlete = loader.load_athlete("atleta_01")
    print_athlete_summary(athlete)
