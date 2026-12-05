"""
2-Conv CNN Inference Runner for Latency/Throughput Study

Architecture: Conv1(1→8, k=5) → ReLU1 → Conv2(8→16, k=3) → ReLU2 → Linear(16→1)

Usage:
    python tests/run_cnn_2conv_inference.py --macs-conv1 2 --macs-conv2 2
    python tests/run_cnn_2conv_inference.py --macs-conv1 4 --macs-conv2 2 --testcase test_forward_pass_simple
    python tests/run_cnn_2conv_inference.py --macs-conv1 2 --macs-conv2 4 --waves

Author: Salih (Thesis Project)
Date: 2026-03-15
"""

import argparse
import os
from pathlib import Path
from cocotb_tools.runner import get_runner


def run_tests():
    parser = argparse.ArgumentParser(description="2-Conv CNN Inference Runner")
    parser.add_argument("--macs-conv1", type=int, default=2, choices=[1, 2, 4, 8],
                        help="Number of MAC units for Conv1 (default: 2)")
    parser.add_argument("--macs-conv2", type=int, default=2, choices=[1, 2, 4, 8],
                        help="Number of MAC units for Conv2 (default: 2)")
    parser.add_argument("--testcase", type=str, default=None,
                        help="Specific test to run (default: all)")
    parser.add_argument("--waves", action="store_true",
                        help="Enable waveform generation")
    args = parser.parse_args()

    # Pass MAC config to test via environment
    os.environ["NUM_MAC_UNITS_CONV1"] = str(args.macs_conv1)
    os.environ["NUM_MAC_UNITS_CONV2"] = str(args.macs_conv2)

    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    runner = get_runner("ghdl")

    sources = [
        # Package with clog2 function and shift_register
        project_root / "conv1d_multichannel.vhd",

        # Core components
        project_root / "quantized_mac.vhd",
        project_root / "valid_pulse_filter.vhd",

        # Network layers
        project_root / "conv1d_multichannel_mux_v1_trainable.vhd",
        project_root / "relu_simple.vhd",
        project_root / "linear_layer.vhd",

        # Top-level
        project_root / "cnn_2conv_inference.vhd",
    ]

    parameters = {
        "NUM_MAC_UNITS_CONV1": args.macs_conv1,
        "NUM_MAC_UNITS_CONV2": args.macs_conv2,
    }

    print("=" * 70)
    print("2-CONV CNN INFERENCE - LATENCY/THROUGHPUT STUDY")
    print("=" * 70)
    print(f"Architecture: Conv1(1→8, k=5) → ReLU1 → Conv2(8→16, k=3) → ReLU2 → Linear(16→1)")
    print(f"Conv1 MACs: {args.macs_conv1} (time slots: {-(-8 // args.macs_conv1)})")
    print(f"Conv2 MACs: {args.macs_conv2} (time slots: {-(-16 // args.macs_conv2)})")
    print(f"Total parameters: 441 (Conv1: 40, Conv2: 384, Linear: 17)")
    if args.testcase:
        print(f"Test: {args.testcase}")
    print("=" * 70)

    runner.build(
        sources=sources,
        hdl_toplevel="cnn_2conv_inference",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
        parameters=parameters,
    )

    runner.test(
        hdl_toplevel="cnn_2conv_inference",
        test_args=["--std=08"],
        test_module="test_cnn_2conv_inference",
        testcase=args.testcase,
        waves=args.waves,
    )


if __name__ == "__main__":
    run_tests()
