import os
import h5py
import numpy as np
import pandas as pd
from src.models import Athlete, ImuReading, TrialData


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

    def load_trial(self, athlete_id: str, trial_name: str) -> TrialData:
        """Loads a single trial for a given athlete."""
        trial_rows = self.trials_index[
            (self.trials_index["athlete_id"] == athlete_id) & 
            (self.trials_index["trial_type"] == trial_name)
        ]
        trial_row = trial_rows.iloc[0]
        file_path = os.path.join(self.data_root,"raw", trial_row["source_files"])
        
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

        with h5py.File(file_path, "r") as f:
            for _, s_row in active_sensors.iterrows():
                raw_id = s_row["raw_sensor_id"]    # e.g. "SI-000681"
                seg_name = s_row["segment_name"]   # e.g. "trunk"

                # 1. Access the calibrated sensor group in HDF5
                sensor_grp = f[raw_id]["Calibrated"]

                # 2. Slice calibrated streams between start_idx and end_idx
                acc = sensor_grp["Accelerometers"][start_idx:end_idx, :]
                gyr = sensor_grp["Gyroscopes"][start_idx:end_idx, :]
                quat = sensor_grp["Orientation"][start_idx:end_idx, :]

                # 3. Instantiate ImuReading and store it under its anatomical segment name
                sensors_dict[seg_name] = ImuReading(
                    sensor_id=seg_name,   # e.g. "trunk"
                    fs=fs,
                    time=time_array,
                    acc = acc,
                    gyr = gyr,
                    quat = quat
                )
        trial = TrialData(
            trial_name = trial_name,
            athlete_id = athlete_id,  
            sensors = sensors_dict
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

        athlete = Athlete(
            athlete_id = row["athlete_id"],
            category = row["category"],
            sex = row["sex"],
            age_years = int(row["age_years"]),
            height_m =  float(row["height_m"]),
            weight_kg = float(row["weight_kg"]),
            stance = row["stance"]
        )

        # Load all trials for this athlete from the index
        athlete_trials = self.trials_index[self.trials_index["athlete_id"] == athlete_id]
        for _, t_row in athlete_trials.iterrows():
            t_name = t_row["trial_type"]   # e.g. "statica", "fe_dx", "discesa_1"...
            
            # Load trial data using helper method
            trial_obj = self.load_trial(athlete_id, t_name)
            
            # Add trial to athlete container
            athlete.add_trial(trial_obj)
        return athlete