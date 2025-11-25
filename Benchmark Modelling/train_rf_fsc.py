import os
import re
import time
import joblib
import warnings
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")


# =========================================================
# Configuration
# =========================================================
CONFIG = {
    "ROOT_DIR": r"G:\2021_snow_season",
    "TRAIN_TXT": "Training.txt",
    "VAL_TXT": "Validation.txt",
    "TEST_TXT": "Testing.txt",

    # Filenames follow: YYYYMMDD_rowcol_label.tif
    "FNAME_REGEX": r"^(\d{8})_([a-zA-Z]\d+[a-zA-Z]\d+)_(\d+)\.tif$",

    # Random Forest parameters
    "N_ESTIMATORS": 200,
    "MAX_FEATURES": "sqrt",
    "MAX_DEPTH": 20,
    "N_JOBS": 1,
    "RANDOM_STATE": 42,

    # Output
    "OUT_DIR": r"G:\2021_snow_season\02_model_results",
    "BEST_MODEL_FILENAME": r"model\rf_best_model_R.joblib",
    "RESULTS_EXCEL": r"result\rf_fsc_results_R.xlsx",

    # Sampling fraction for training/validation
    "SAMPLE_FRACTION": 0.01
}

os.makedirs(CONFIG["OUT_DIR"], exist_ok=True)

BEST_MODEL_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["BEST_MODEL_FILENAME"])
RESULTS_EXCEL_PATH = os.path.join(CONFIG["OUT_DIR"], CONFIG["RESULTS_EXCEL"])

FNAME_RE = re.compile(CONFIG["FNAME_REGEX"], re.IGNORECASE)


# =========================================================
# Utility functions
# =========================================================
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute RMSE, MAE, and Pearson correlation coefficient (R).

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth FSC values.
    y_pred : np.ndarray
        Predicted FSC values.

    Returns
    -------
    rmse : float
        Root Mean Square Error.
    mae : float
        Mean Absolute Error.
    r_value : float
        Pearson correlation coefficient.
    """
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = mean_absolute_error(y_true, y_pred)

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        r_value = np.nan
    else:
        r_value = np.corrcoef(y_true, y_pred)[0, 1]

    return rmse, mae, r_value


def sample_subset(X: np.ndarray, y: np.ndarray, fraction: float = 0.001,
                  random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly sample a subset of the dataset.

    Parameters
    ----------
    X : np.ndarray
        Input feature matrix.
    y : np.ndarray
        Output target vector.
    fraction : float
        Fraction of samples to retain.
    random_state : int
        Random seed.

    Returns
    -------
    X_sub : np.ndarray
    y_sub : np.ndarray
    """
    n = X.shape[0]
    n_sample = max(1, int(n * fraction))
    rng = np.random.default_rng(random_state)
    indices = rng.choice(n, n_sample, replace=False)
    return X[indices], y[indices]


# =========================================================
# Data loading
# =========================================================
def load_split_to_xy(root_dir: str, split_name: str, txt_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load all samples for a given split (Training / Validation / Testing).

    Parameters
    ----------
    root_dir : str
        Root dataset directory.
    split_name : str
        Name of the split folder, e.g. "Training".
    txt_name : str
        List file containing image names.

    Returns
    -------
    X : np.ndarray
        All feature samples from 20-band attribute images.
    y : np.ndarray
        All pixel FSC values.
    """
    txt_path_a = os.path.join(root_dir, txt_name)
    txt_path_b = os.path.join(root_dir, split_name, txt_name)

    txt_path = txt_path_a if os.path.isfile(txt_path_a) else txt_path_b
    if not os.path.isfile(txt_path):
        raise FileNotFoundError(f"Could not find list file: {txt_path}")

    attr_dir_split = os.path.join(root_dir, split_name)
    fsc_dir_split = os.path.join(root_dir, split_name, "FSC")
    fsc_dir_root = os.path.join(root_dir, "FSC")

    with open(txt_path, "r", encoding="utf-8") as f:
        img_names = [line.strip() for line in f if line.strip()]

    X_list, y_list = [], []

    for img_name in tqdm(img_names, desc=f"Loading {split_name}", unit="file"):
        match = FNAME_RE.match(os.path.basename(img_name))
        if not match:
            print(f"[WARN] Filename does not match pattern: {img_name}")
            continue

        date, rowcol, label = match.group(1), match.group(2), match.group(3)

        # Resolve attribute image path
        if os.path.isabs(img_name):
            attr_path = img_name
        else:
            c1 = os.path.join(attr_dir_split, img_name)
            c2 = os.path.join(root_dir, img_name)
            attr_path = c1 if os.path.isfile(c1) else (c2 if os.path.isfile(c2) else None)

        if attr_path is None:
            print(f"[WARN] Attribute image not found: {img_name}")
            continue

        # Resolve FSC label path
        fsc_filename = f"{date}_{rowcol}_{label}_FSC.tif"
        c1 = os.path.join(fsc_dir_split, fsc_filename)
        c2 = os.path.join(fsc_dir_root, fsc_filename)
        fsc_path = c1 if os.path.isfile(c1) else (c2 if os.path.isfile(c2) else None)

        if fsc_path is None:
            print(f"[WARN] FSC image not found: {fsc_filename}")
            continue

        try:
            with rasterio.open(attr_path) as src_attr:
                attr_arr = src_attr.read().astype(np.float32)
            with rasterio.open(fsc_path) as src_fsc:
                fsc_arr = src_fsc.read(1).astype(np.float32) * 0.01
        except Exception as e:
            print(f"[WARN] Failed reading raster: {e}")
            continue

        if attr_arr.shape[0] != 20 or attr_arr.shape[1:] != fsc_arr.shape:
            print(f"[WARN] Raster size mismatch: {attr_path}")
            continue

        H, W = fsc_arr.shape
        X_list.append(attr_arr.reshape(20, -1).T)
        y_list.append(fsc_arr.reshape(-1))

    if len(X_list) == 0:
        return np.zeros((0, 20), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return X, y


# =========================================================
# Main workflow
# =========================================================
def main():
    t_start = time.time()
    print("=== Random Forest for FSC Estimation (CorrCoef R) ===")

    root_dir = CONFIG["ROOT_DIR"]
    sample_fraction = CONFIG["SAMPLE_FRACTION"]

    # -----------------------------------------------------
    # Load all splits
    # -----------------------------------------------------
    print("\n1) Loading datasets ...")
    X_train_raw, y_train_raw = load_split_to_xy(root_dir, "Training", CONFIG["TRAIN_TXT"])
    X_val_raw, y_val_raw = load_split_to_xy(root_dir, "Validation", CONFIG["VAL_TXT"])
    X_test_raw, y_test_raw = load_split_to_xy(root_dir, "Testing", CONFIG["TEST_TXT"])

    print(f"\nOriginal sample sizes: "
          f"Train={len(y_train_raw)}, Val={len(y_val_raw)}, Test={len(y_test_raw)}")

    # Random sampling to reduce training size
    X_train, y_train = sample_subset(X_train_raw, y_train_raw, sample_fraction, CONFIG["RANDOM_STATE"])
    X_val, y_val = sample_subset(X_val_raw, y_val_raw, sample_fraction, CONFIG["RANDOM_STATE"])
    print(f"Sampled sizes: Train={len(y_train)}, Val={len(y_val)}")

    # -----------------------------------------------------
    # Train Random Forest
    # -----------------------------------------------------
    print("\n2) Training RandomForestRegressor ...")
    rf = RandomForestRegressor(
        n_estimators=CONFIG["N_ESTIMATORS"],
        max_features=CONFIG["MAX_FEATURES"],
        max_depth=CONFIG["MAX_DEPTH"],
        n_jobs=CONFIG["N_JOBS"],
        random_state=CONFIG["RANDOM_STATE"]
    )
    rf.fit(X_train, y_train)

    # Validation metrics
    y_val_pred = rf.predict(X_val)
    rmse, mae, r_value = compute_metrics(y_val, y_val_pred)
    print(f"Validation -> RMSE={rmse:.2f}, MAE={mae:.2f}, R={r_value:.2f}")

    # Save the model
    joblib.dump(rf, BEST_MODEL_PATH)
    print(f"Model saved: {BEST_MODEL_PATH}")

    # -----------------------------------------------------
    # Evaluate on full datasets
    # -----------------------------------------------------
    print("\n3) Evaluating on full datasets ...")
    model = joblib.load(BEST_MODEL_PATH)

    results: Dict[str, Dict[str, Any]] = {}

    for name, (X_full, y_full) in zip(
        ["Train", "Val", "Test"],
        [(X_train_raw, y_train_raw), (X_val_raw, y_val_raw), (X_test_raw, y_test_raw)]
    ):
        y_pred_full = model.predict(X_full)
        rmse, mae, r_value = compute_metrics(y_full, y_pred_full)
        results[name] = {"RMSE": rmse, "MAE": mae, "R": r_value}
        print(f"{name} -> RMSE={rmse:.2f}, MAE={mae:.2f}, R={r_value:.2f}")

    os.makedirs(os.path.dirname(RESULTS_EXCEL_PATH), exist_ok=True)
    df = pd.DataFrame(results).T.round(2)
    df.to_excel(RESULTS_EXCEL_PATH, float_format="%.2f")
    print(f"\nResults saved: {RESULTS_EXCEL_PATH}")

    t_end = time.time()
    print(f"\nTotal time: {(t_end - t_start) / 60:.2f} minutes")


if __name__ == "__main__":
    main()
