"""
ECG Classifier Inference Demo - FPGA with PyTorch Pretrained Weights

Demonstrates FPGA inference using weights trained in PyTorch:
  1. Load pretrained weights (93.3% accuracy)
  2. Run inference on real ECG5000 test samples
  3. Validate hardware output matches PyTorch

Architecture: Conv1d(1→8, k=5) → ReLU → Linear(8→1)

Tests:
  - test_inference_pretrained_weights: Main demo (100 samples)
  - test_pytorch_hardware_comparison: Validate vs PyTorch
  - test_inference_timing: Measure performance

Usage:
    python tests/run_cnn_training_real_inference.py

To view waveforms:
    gtkwave sim_build/cnn_training_system_real_inference.ghw

Author: [Thesis Project]
Date: 2025-01-26 (Pretrained weights demo)
"""

import argparse
import os
from pathlib import Path
from cocotb_tools.runner import get_runner


def run_tests():
    """Run CNN training system tests with real ECG data and inference mode support"""
    parser = argparse.ArgumentParser(description="ECG Classifier Inference Runner")
    parser.add_argument("--macs", type=int, default=2, choices=[1, 2, 4, 8, 16, 32, 64],
                        help="Number of MAC units (default: 2)")
    parser.add_argument("--channels", type=int, default=8,
                        help="Number of conv output channels (default: 8)")
    parser.add_argument("--testcase", type=str, default=None,
                        help="Specific test to run (default: all)")
    parser.add_argument("--waves", action="store_true",
                        help="Enable waveform generation")
    args = parser.parse_args()

    NUM_MACS = args.macs
    CONV_OUTPUT_CH = args.channels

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
    print("ECG CLASSIFIER INFERENCE DEMO")
    print("="*70)
    print(f"Architecture: Conv1D(1→{CONV_OUTPUT_CH}, k=5) → ReLU → Linear({CONV_OUTPUT_CH}→1)")
    print(f"Input: 64 samples (ECG5000 dataset)")
    print(f"Conv output channels: {CONV_OUTPUT_CH}")
    print(f"MAC units: {NUM_MACS} (time-multiplexed)")
    print(f"Time slots: {-(-CONV_OUTPUT_CH // NUM_MACS)}")
    if args.testcase:
        print(f"Test: {args.testcase}")
    print("="*70)

    # Pass CONV_OUTPUT_CH to test via environment variable
    os.environ["CONV_OUTPUT_CH"] = str(CONV_OUTPUT_CH)

    parameters = {
        "NUM_MAC_UNITS": NUM_MACS,
        "CONV_OUTPUT_CH": CONV_OUTPUT_CH,
    }

    runner.build(
        sources=sources,
        hdl_toplevel="cnn_training_system_real_inference",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
        parameters=parameters,
    )

    # Run tests
    runner.test(
        hdl_toplevel="cnn_training_system_real_inference",
        test_args=["--std=08"],
        test_module="test_cnn_training_real_inference",
        testcase=args.testcase,
        waves=args.waves,
    )


if __name__ == "__main__":
    run_tests()
