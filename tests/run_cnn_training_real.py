"""
Runner for CNN Training System with Real ECG5000 Data
WITH INFERENCE MODE SUPPORT

Tests the complete CNN training pipeline for binary ECG classification:
  Conv1D(1→8, k=5) → ReLU → Linear(8→1) → MSE Loss → Backprop

NEW: Supports inference mode for proper test set evaluation
  - inference_mode='1': Skip backward pass, no weight updates (2.5x faster)
  - inference_mode='0': Full training pipeline

Architecture designed for real ECG5000 dataset:
  - Input: 64 samples (resampled from 140)
  - 8 feature channels
  - Kernel size 5 (captures QRS complex)
  - Binary classification (normal/abnormal)
  - 49 trainable parameters

Usage:
    python tests/run_cnn_training_real.py

To run specific test:
    Edit testcase= parameter below

To view waveforms:
    gtkwave sim_build/cnn_training_system_real_inference.ghw

Author: [Thesis Project]
Date: 2025-01-21 (Updated to use inference mode)
"""

from pathlib import Path
from cocotb_tools.runner import get_runner


def run_tests():
    """Run CNN training system tests with real ECG data"""
    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    runner = get_runner("ghdl")

    # All required VHDL source files
    sources = [
        # Package with clog2 function and shift_register entity
        project_root / "conv1d_multichannel.vhd",

        # Core components
        project_root / "quantized_mac.vhd",
        project_root / "valid_pulse_filter.vhd",

        # Network layers
        project_root / "conv1d_multichannel_mux_v1_trainable.vhd",
        project_root / "relu_simple.vhd",
        project_root / "linear_layer.vhd",

        # Training components
        project_root / "mse_loss.vhd",
        project_root / "sgd_optimizer.vhd",

        # Top-level training system for REAL ECG data WITH INFERENCE MODE
        project_root / "cnn_training_system_real_inference.vhd",
    ]

    # Build the design
    print("="*70)
    print("Building CNN Training System for Real ECG5000 - INFERENCE MODE")
    print("="*70)
    print(f"Architecture: Conv1D(1→8, k=5) → ReLU → Linear(8→1)")
    print(f"Input: 64 samples (resampled from ECG5000)")
    print(f"Parameters: 49 (40 conv + 8 linear + 1 bias)")
    print(f"MACs: 2 (time-multiplexed)")
    print()
    print("INFERENCE MODE SUPPORT:")
    print("  - inference_mode='1': Inference only (2.5x faster, no weight updates)")
    print("  - inference_mode='0': Training mode (full pipeline)")
    print("  - Tests automatically use inference mode for test evaluation")
    print("="*70)

    runner.build(
        sources=sources,
        hdl_toplevel="cnn_training_system_real_inference",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Run tests
    runner.test(
        hdl_toplevel="cnn_training_system_real_inference",
        test_args=["--std=08"],
        test_module="test_cnn_training_real",
        # Run specific test (uncomment one):
        # testcase="test_forward_pass_simple",
        # testcase="test_training_convergence_synthetic",
         testcase="test_real_ecg_training",
        # testcase="test_weight_update_verification",
        # Run both training tests that save data for thesis figures:
        waves=False,  # Disable waves for faster execution
    )


if __name__ == "__main__":
    run_tests()
