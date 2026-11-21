import os
import h5py
import numpy as np
import pandas as pd
from src.models import Athlete, ImuReading, TrialData
from contextlib import nullcontext

class DataLoader:
    """
    Handles loading of raw biomechanical sensor data (OPAL HDF5 & COMETA C3D)
    and mapping them to Athlete and TrialData domain objects using CSV metadata.
    """
    def __init__(self, data_root: str):
        self.data_root = data_root
        self.metadata_dir = os.path.join(data_root, "raw", "metadata")  

        # 1. Define csv paths
        self.athletes_meta_path = os.path.join(self.metadata_dir, "athletes_metadata.csv")
        self.trials_index_path = os.path.join(self.metadata_dir, "trials_index.csv")
        self.sensors_mapping_path = os.path.join(self.metadata_dir, "sensors_mapping.csv")

        # 2. Load metadata into memory
        self.athletes_info = pd.read_csv(self.athletes_meta_path)
        self.trials_index = pd.read_csv(self.trials_index_path)
        self.sensors_mapping = pd.read_csv(self.sensors_mapping_path)    

    def _parse_sample_list(self, val):
        """Converts a string like '777;990;1278' into a 0-based NumPy array."""
        if pd.isna(val):
            return None

        return np.fromstring(val, sep=";", dtype=int)

           

    def _read_sensors(
        self, 
        h5_file, 
        active_sensors, 
        start_idx: int, 
        end_idx: int, 
        fs: float, 
        time_array: np.ndarray,
    ) -> dict:
        """Reads sensor data from HDF5 file for active sensors."""
        sensors_dict = {}

        for _, s_row in active_sensors.iterrows():
            raw_id = s_row["raw_sensor_id"]    # e.g. "SI-000681"
            seg_name = s_row["segment_name"]   # e.g. "trunk"

            # 1. Access the calibrated sensor group in HDF5
            sensor_grp = h5_file[raw_id]["Calibrated"]

            # 2. Slice calibrated streams between start_idx and end_idx
            acc = sensor_grp["Accelerometers"][start_idx:end_idx, :]
            gyr = sensor_grp["Gyroscopes"][start_idx:end_idx, :]
            mag = (
                sensor_grp["Magnetometers"][start_idx:end_idx, :]
                if "Magnetometers" in sensor_grp
                else None
            )
            quat = sensor_grp["Orientation"][start_idx:end_idx, :]

            # 3. Instantiate ImuReading and store it under its anatomical segment name
            sensors_dict[seg_name] = ImuReading(
                sensor_id=seg_name,   # e.g. "trunk"
                fs=fs,
                time=time_array,
                acc=acc,
                gyr=gyr,
                mag=mag,
                quat=quat,
            )
        return sensors_dict

    def load_trial(self, athlete_id: str, trial_name: str, h5_file=None) -> TrialData:
        """Loads a single trial for a given athlete."""
        
        
        trial_rows = self.trials_index[
            (self.trials_index["athlete_id"] == athlete_id) & 
            (self.trials_index["trial_type"] == trial_name)
        ]
        
        if trial_rows.empty:
            raise ValueError(f"Trial '{trial_name}' not found for athlete '{athlete_id}'.")
        
        trial_row = trial_rows.iloc[0]
        
        file_path = os.path.join(self.data_root,"raw", trial_row["source_files"])

        # If h5_file is already provided, use nullcontext (does NOT close the file on exit).
        # Otherwise, open the HDF5 file from disk (automatically closed on exit).
        file_context = nullcontext(h5_file) if h5_file is not None else h5py.File(file_path, "r")

        # 1. Get sensor keys active for this athlete (from sensors_mapping.csv)
        active_sensors = self.sensors_mapping[
            (self.sensors_mapping["athlete_id"] == athlete_id) & 
            (self.sensors_mapping["is_active"] == True)
        ]
        start_idx = int(trial_row["start_sample"])  
        end_idx = int(trial_row["end_sample"])
        fs = float(trial_row["index_fs_hz"])
        n_samples = end_idx - start_idx
        time_array = np.arange(n_samples) / fs
        sensors_dict = {}


        with file_context as f:
            sensors_dict = self._read_sensors(
                f, active_sensors, start_idx, end_idx, fs, time_array
            )

        video_gates = self._parse_sample_list(trial_row["video_sync_gates_samples"])
        video_edges = self._parse_sample_list(trial_row["video_sync_edges_samples"])
        
        trial = TrialData(
            trial_name = trial_name,
            athlete_id = athlete_id,  
            sensors = sensors_dict,
            video_gates = video_gates,
            video_edges = video_edges
        )
        return trial
    
    def load_athlete(self, athlete_id: str) -> Athlete:
        """
        Loads an Athlete object populated with demographic metadata and all their trials.
        
        Args:
            athlete_id: Unique identifier (e.g. 'atleta_01').
            
        Returns:
            Athlete domain instance.
        """
        athlete_rows = self.athletes_info[self.athletes_info["athlete_id"] == athlete_id]
        if athlete_rows.empty:
            raise ValueError(f"Athlete {athlete_id} not found in metadata.")
        
        row = athlete_rows.iloc[0]

        def _opt_float(col: str) -> float | None:
            val = row.get(col)
            return float(val) if pd.notna(val) else None

        imu_dist_cols = {
            "shank_r": "imu_shank_r_cm",
            "thigh_r": "imu_thigh_r_cm",
            "shank_l": "imu_shank_l_cm",
            "thigh_l": "imu_thigh_l_cm",
            "pelvis_c7": "imu_pelvis_c7_cm",
            "trunk_ij": "imu_trunk_ij_cm",
        }
        imu_distances = {
            k: float(row[col])
            for k, col in imu_dist_cols.items()
            if col in row and pd.notna(row[col])
        }

        athlete = Athlete(
            athlete_id=row["athlete_id"],
            category=row["category"],
            sex=row["sex"],
            age_years=int(row["age_years"]),
            height_m=float(row["height_m"]),
            weight_kg=float(row["weight_kg"]),
            stance=row["stance"],
            shank_length_cm=_opt_float("shank_length_cm"),
            thigh_length_cm=_opt_float("thigh_length_cm"),
            trunk_length_cm=_opt_float("trunk_length_cm"),
            head_length_cm=_opt_float("head_length_cm"),
            binding_distance_cm=_opt_float("binding_distance_cm"),
            imu_distances_cm=imu_distances,
        )

        # Load all trials for this athlete from the index
        athlete_trials = self.trials_index[self.trials_index["athlete_id"] == athlete_id]
        # Retrieve the source file path from the first recorded trial
        rel_path = athlete_trials.iloc[0]["source_files"]
        file_path = os.path.join(self.data_root, "raw", rel_path)
        with h5py.File(file_path, "r") as f:
            for _, t_row in athlete_trials.iterrows():
                t_name = t_row["trial_type"]   # e.g. "statica", "fe_dx", "discesa_1"...
                trial_obj = self.load_trial(athlete_id, t_name, h5_file = f)
                athlete.add_trial(trial_obj)
        return athlete