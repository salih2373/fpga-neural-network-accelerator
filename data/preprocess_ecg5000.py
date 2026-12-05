#!/usr/bin/env python3
"""
Preprocessing script for real ECG5000 dataset.

Downloads and preprocesses the ECG5000 dataset for use with the
cnn_training_system_real.vhd hardware training system.

Dataset: ECG5000 from UCR Time Series Classification Archive
- Original: 5000 samples, 140 time points, 5 classes
- Processed: Resampled to 64 points, binary classification (normal/abnormal)

Usage:
    python data/preprocess_ecg5000.py

Output files:
    data/ECG5000/X_train_real.npy  - Training signals (500, 64)
    data/ECG5000/y_train_real.npy  - Training labels (500,)
    data/ECG5000/X_test_real.npy   - Test signals (4500, 64)
    data/ECG5000/y_test_real.npy   - Test labels (4500,)

Author: [Thesis Project]
Date: 2025-01-18
"""

import os
import sys
import urllib.request
import zipfile
import numpy as np
from pathlib import Path

# Try to import scipy for resampling
try:
    from scipy.signal import resample
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not found. Will use simple interpolation instead.")


def download_ecg5000(data_dir: Path) -> bool:
    """Download ECG5000 dataset if not already present."""

    # Check if files already exist (in data_dir or ECG5000 subdirectory)
    train_file = data_dir / "ECG5000_TRAIN.txt"
    test_file = data_dir / "ECG5000_TEST.txt"

    # Also check ECG5000 subdirectory
    train_file_sub = data_dir / "ECG5000" / "ECG5000_TRAIN.txt"
    test_file_sub = data_dir / "ECG5000" / "ECG5000_TEST.txt"

    if train_file.exists() and test_file.exists():
        print("ECG5000 dataset already downloaded.")
        return True

    if train_file_sub.exists() and test_file_sub.exists():
        print("ECG5000 dataset found in ECG5000 subdirectory.")
        return True

    # URLs for ECG5000 dataset
    url = "http://www.timeseriesclassification.com/Downloads/ECG5000.zip"
    zip_path = data_dir / "ECG5000.zip"

    print(f"Downloading ECG5000 dataset from {url}...")

    try:
        # Download with progress
        def reporthook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 / total_size)
                sys.stdout.write(f"\rDownloading: {percent:.1f}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, zip_path, reporthook)
        print("\nDownload complete.")

        # Extract
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

        # Clean up zip file
        zip_path.unlink()
        print("Extraction complete.")

        return True

    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nPlease download manually:")
        print(f"  1. Go to: {url}")
        print(f"  2. Extract to: {data_dir}")
        return False


def simple_resample(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Simple linear interpolation for resampling (no scipy needed)."""
    original_length = len(signal)
    original_indices = np.arange(original_length)
    target_indices = np.linspace(0, original_length - 1, target_length)
    return np.interp(target_indices, original_indices, signal)


def preprocess_ecg5000(data_dir: Path, target_length: int = 64):
    """
    Preprocess ECG5000 dataset for hardware training.

    Args:
        data_dir: Directory containing raw ECG5000 files
        target_length: Number of samples to resample to (default: 64)

    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """

    print(f"\nPreprocessing ECG5000 dataset...")
    print(f"  Target length: {target_length} samples")

    # Load raw data
    # ECG5000 format: first column is label, rest are time series values
    train_file = data_dir / "ECG5000_TRAIN.txt"
    test_file = data_dir / "ECG5000_TEST.txt"

    # Check for alternative file locations (might be in subdirectory)
    if not train_file.exists():
        alt_train = data_dir / "ECG5000" / "ECG5000_TRAIN.txt"
        alt_test = data_dir / "ECG5000" / "ECG5000_TEST.txt"
        if alt_train.exists():
            train_file = alt_train
            test_file = alt_test

    if not train_file.exists():
        raise FileNotFoundError(f"Could not find ECG5000_TRAIN.txt in {data_dir}")

    print(f"  Loading from: {train_file}")

    train_data = np.loadtxt(train_file)
    test_data = np.loadtxt(test_file)

    print(f"  Raw train shape: {train_data.shape}")
    print(f"  Raw test shape: {test_data.shape}")

    # Split labels and features
    y_train_raw = train_data[:, 0]
    X_train_raw = train_data[:, 1:]
    y_test_raw = test_data[:, 0]
    X_test_raw = test_data[:, 1:]

    original_length = X_train_raw.shape[1]
    print(f"  Original signal length: {original_length}")

    # Resample to target length
    print(f"  Resampling {original_length} → {target_length}...")

    if HAS_SCIPY:
        X_train = np.array([resample(x, target_length) for x in X_train_raw])
        X_test = np.array([resample(x, target_length) for x in X_test_raw])
    else:
        X_train = np.array([simple_resample(x, target_length) for x in X_train_raw])
        X_test = np.array([simple_resample(x, target_length) for x in X_test_raw])

    # Normalize to [-0.9, 0.9] range for Q8.8 fixed-point (leave headroom)
    # Use global min/max to maintain consistency
    global_min = min(X_train.min(), X_test.min())
    global_max = max(X_train.max(), X_test.max())

    print(f"  Original value range: [{global_min:.3f}, {global_max:.3f}]")

    # Normalize to [-0.9, 0.9]
    X_train = 0.9 * (2 * (X_train - global_min) / (global_max - global_min) - 1)
    X_test = 0.9 * (2 * (X_test - global_min) / (global_max - global_min) - 1)

    print(f"  Normalized value range: [{X_train.min():.3f}, {X_train.max():.3f}]")

    # Convert to binary classification
    # ECG5000 classes: 1=Normal, 2-5=Abnormal
    # Binary: 0=Normal, 1=Abnormal
    y_train = (y_train_raw != 1).astype(np.float32)
    y_test = (y_test_raw != 1).astype(np.float32)

    # Print class distribution
    train_normal = (y_train == 0).sum()
    train_abnormal = (y_train == 1).sum()
    test_normal = (y_test == 0).sum()
    test_abnormal = (y_test == 1).sum()

    print(f"\n  Class distribution:")
    print(f"    Train: {train_normal} normal (0), {train_abnormal} abnormal (1)")
    print(f"    Test:  {test_normal} normal (0), {test_abnormal} abnormal (1)")
    print(f"    Train balance: {train_normal/(train_normal+train_abnormal)*100:.1f}% / {train_abnormal/(train_normal+train_abnormal)*100:.1f}%")

    return X_train.astype(np.float32), y_train, X_test.astype(np.float32), y_test


def save_processed_data(data_dir: Path, X_train, y_train, X_test, y_test):
    """Save preprocessed data to numpy files."""

    output_dir = data_dir / "ECG5000"
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / "X_train_real.npy", X_train)
    np.save(output_dir / "y_train_real.npy", y_train)
    np.save(output_dir / "X_test_real.npy", X_test)
    np.save(output_dir / "y_test_real.npy", y_test)

    print(f"\nSaved preprocessed data to {output_dir}:")
    print(f"  X_train_real.npy: {X_train.shape}")
    print(f"  y_train_real.npy: {y_train.shape}")
    print(f"  X_test_real.npy:  {X_test.shape}")
    print(f"  y_test_real.npy:  {y_test.shape}")


def visualize_samples(X_train, y_train, num_samples: int = 4):
    """Visualize sample ECG signals (if matplotlib available)."""
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 6))
        axes = axes.flatten()

        # Get indices for normal and abnormal samples
        normal_idx = np.where(y_train == 0)[0][:2]
        abnormal_idx = np.where(y_train == 1)[0][:2]

        for i, idx in enumerate(normal_idx):
            axes[i].plot(X_train[idx])
            axes[i].set_title(f"Normal (Class 0) - Sample {idx}")
            axes[i].set_xlabel("Sample")
            axes[i].set_ylabel("Normalized Value")
            axes[i].grid(True, alpha=0.3)

        for i, idx in enumerate(abnormal_idx):
            axes[i+2].plot(X_train[idx], color='red')
            axes[i+2].set_title(f"Abnormal (Class 1) - Sample {idx}")
            axes[i+2].set_xlabel("Sample")
            axes[i+2].set_ylabel("Normalized Value")
            axes[i+2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("data/ECG5000/sample_visualization.png", dpi=150)
        print("\nSaved sample visualization to data/ECG5000/sample_visualization.png")
        plt.close()

    except ImportError:
        print("\nNote: matplotlib not available, skipping visualization")


def main():
    """Main preprocessing pipeline."""

    # Set up paths
    script_dir = Path(__file__).parent
    data_dir = script_dir

    print("=" * 60)
    print("ECG5000 Dataset Preprocessing for FPGA Training")
    print("=" * 60)

    # Step 1: Download dataset
    if not download_ecg5000(data_dir):
        print("\nFailed to download dataset. Exiting.")
        sys.exit(1)

    # Step 2: Preprocess
    X_train, y_train, X_test, y_test = preprocess_ecg5000(data_dir, target_length=64)

    # Step 3: Save
    save_processed_data(data_dir, X_train, y_train, X_test, y_test)

    # Step 4: Visualize (optional)
    visualize_samples(X_train, y_train)

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run test: python tests/run_cnn_training_real.py")
    print("  2. View waveforms: gtkwave sim_build/cnn_training_system_real.ghw")


if __name__ == "__main__":
    main()
