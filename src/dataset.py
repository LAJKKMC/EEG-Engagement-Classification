import os
import pandas as pd
import numpy as np


class EEGDataset:
    def __init__(
        self,
        subject_path,
        window_size=2.5,
        use_wearable=False,
        normalize_eeg=True,
    ):
        self.subject_path = subject_path
        self.window_size = window_size
        self.use_wearable = use_wearable
        self.normalize_eeg = normalize_eeg

        self.eeg_file = os.path.join(subject_path, "EEG_recording.csv")
        self.label_file = os.path.join(subject_path, "n_back_responses.csv")

        self.hr_left_file = os.path.join(subject_path, "Left_HR.csv")
        self.hr_right_file = os.path.join(subject_path, "Right_HR.csv")
        self.eda_left_file = os.path.join(subject_path, "Left_EDA.csv")
        self.eda_right_file = os.path.join(subject_path, "Right_EDA.csv")

    def load_data(self):
        self.eeg = pd.read_csv(self.eeg_file)
        self.labels = pd.read_csv(self.label_file)

        self.eeg["timestamps"] = self.eeg["timestamps"].astype(float)

        if self.use_wearable:
            self.hr_left = self.load_empatica_sensor(self.hr_left_file, "HR")
            self.hr_right = self.load_empatica_sensor(self.hr_right_file, "HR")

            self.eda_left = self.load_empatica_sensor(self.eda_left_file, "EDA")
            self.eda_right = self.load_empatica_sensor(self.eda_right_file, "EDA")

    def load_empatica_sensor(self, file_path, value_col):
        df = pd.read_csv(file_path)

        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df["start_time_unix"] = pd.to_numeric(df["start_time_unix"], errors="coerce")
        df["sampling_rate"] = pd.to_numeric(df["sampling_rate"], errors="coerce")

        df = df.dropna(subset=[value_col, "start_time_unix", "sampling_rate"])

        start_time = float(df["start_time_unix"].iloc[0])
        sampling_rate = float(df["sampling_rate"].iloc[0])

        timestamps = start_time + np.arange(len(df)) / sampling_rate

        out = pd.DataFrame({
            "timestamp": timestamps,
            "value": df[value_col].values,
        })

        return out

    def extract_sensor_feature(self, df_left, df_right, start_time, end_time):
        left = df_left[
            (df_left["timestamp"] >= start_time)
            & (df_left["timestamp"] <= end_time)
        ]["value"]

        right = df_right[
            (df_right["timestamp"] >= start_time)
            & (df_right["timestamp"] <= end_time)
        ]["value"]

        values = []

        if len(left) > 0:
            values.extend(left.values)

        if len(right) > 0:
            values.extend(right.values)

        if len(values) == 0:
            return None

        values = np.array(values, dtype=float)

        return [
            np.mean(values),
            np.std(values),
        ]

    def extract_samples(self):
        X = []
        y = []

        eeg_time = self.eeg["timestamps"].values
        eeg_channels = ["TP9", "AF7", "AF8", "TP10"]

        onset_cols = [
            col for col in self.labels.columns
            if col.startswith("Stimulus") and col.endswith(".OnsetTime")
        ]

        for _, row in self.labels.iterrows():
            if pd.isna(row["Start_time_unix"]):
                continue

            start_unix = float(row["Start_time_unix"])

            for onset_col in onset_cols:
                onset = row[onset_col]

                if pd.isna(onset):
                    continue

                acc_col = onset_col.replace(".OnsetTime", ".ACC")

                if acc_col not in self.labels.columns:
                    continue

                acc = row[acc_col]

                if pd.isna(acc):
                    continue

                label = int(acc)

                onset_sec = start_unix + float(onset) / 1000.0

                start_time = onset_sec - self.window_size
                end_time = onset_sec + self.window_size

                mask = (
                    (eeg_time >= start_time)
                    & (eeg_time <= end_time)
                )

                segment = self.eeg.loc[mask, eeg_channels]

                if len(segment) < 5:
                    continue

                if self.normalize_eeg:
                    segment = (segment - segment.mean()) / (segment.std() + 1e-6)

                feat = []

                feat.extend(segment.mean().values)
                feat.extend(segment.std().values)
                feat.extend(segment.min().values)
                feat.extend(segment.max().values)
                feat.extend(segment.median().values)
                feat.extend((segment ** 2).mean().values)

                if self.use_wearable:
                    hr_feat = self.extract_sensor_feature(
                        self.hr_left,
                        self.hr_right,
                        start_time,
                        end_time,
                    )

                    eda_feat = self.extract_sensor_feature(
                        self.eda_left,
                        self.eda_right,
                        start_time,
                        end_time,
                    )

                    if hr_feat is None or eda_feat is None:
                        continue

                    feat.extend(hr_feat)
                    feat.extend(eda_feat)

                X.append(feat)
                y.append(label)

        return np.array(X), np.array(y)


def load_multiple_subjects(
    base_path,
    subject_prefix="A",
    window_size=2.5,
    use_wearable=False,
):
    X_all = []
    y_all = []

    for i in range(1, 11):
        subject_name = f"{subject_prefix}{i}"
        subject_path = os.path.join(base_path, subject_name)

        if not os.path.exists(subject_path):
            print(f"[Skip] {subject_name} not found")
            continue

        print(f"Loading {subject_name}...")

        dataset = EEGDataset(
            subject_path,
            window_size=window_size,
            use_wearable=use_wearable,
        )
        dataset.load_data()
        X, y = dataset.extract_samples()

        if len(X) == 0:
            print(f"[Warning] {subject_name} has no valid samples")
            continue

        X_all.append(X)
        y_all.append(y)

    if len(X_all) == 0:
        raise ValueError("No valid subjects loaded.")

    return np.vstack(X_all), np.concatenate(y_all)


def load_selected_subjects(
    base_path,
    subject_names,
    window_size=2.5,
    use_wearable=False,
):
    X_all = []
    y_all = []

    for subject_name in subject_names:
        subject_path = os.path.join(base_path, subject_name)

        if not os.path.exists(subject_path):
            print(f"[Skip] {subject_name} not found")
            continue

        print(f"Loading {subject_name}...")

        dataset = EEGDataset(
            subject_path,
            window_size=window_size,
            use_wearable=use_wearable,
        )
        dataset.load_data()
        X, y = dataset.extract_samples()

        if len(X) == 0:
            print(f"[Warning] {subject_name} has no valid samples")
            continue

        X_all.append(X)
        y_all.append(y)

    if len(X_all) == 0:
        raise ValueError("No valid subjects loaded.")

    return np.vstack(X_all), np.concatenate(y_all)


if __name__ == "__main__":
    subject_path = os.path.join(
        "data",
        "regulation-of-brain-cognitive-states-through-auditory-gustatory-and-olfactory-stimulation-with-wearable-monitoring-1.0.0",
        "Experiment_1",
        "A1",
    )

    dataset = EEGDataset(
        subject_path,
        window_size=2.5,
        use_wearable=True,
    )

    dataset.load_data()
    X, y = dataset.extract_samples()

    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Class distribution:")
    print(pd.Series(y).value_counts().sort_index())