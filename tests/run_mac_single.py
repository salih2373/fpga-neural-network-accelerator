"""
Run a single MAC configuration experiment.

Usage:
    python tests/run_mac_single.py --macs 2

This builds and runs the CNN training system with the specified MAC count.
"""

import argparse
import json
import time
from pathlib import Path
from cocotb_tools.runner import get_runner


def run_experiment(num_macs: int):
    """Run experiment with specified MAC count."""

    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    print("="*60)
    print(f"MAC EXPERIMENT: NUM_MAC_UNITS = {num_macs}")
    print("="*60)

    # Calculate metrics
    output_channels = 8
    time_slots = (output_channels + num_macs - 1) // num_macs
    resource_pct = num_macs / output_channels * 100

    print(f"  Output channels: {output_channels}")
    print(f"  Time slots: {time_slots}")
    print(f"  Resource usage: {resource_pct:.1f}% of fully parallel")
    print("="*60)

    runner = get_runner("ghdl")

    sources = [
        project_root / "conv1d_multichannel.vhd",
        project_root / "quantized_mac.vhd",
        project_root / "valid_pulse_filter.vhd",
        project_root / "conv1d_multichannel_mux_v1_trainable.vhd",
        project_root / "relu_simple.vhd",
        project_root / "linear_layer.vhd",
        project_root / "mse_loss.vhd",
        project_root / "sgd_optimizer.vhd",
        project_root / "cnn_training_system_real.vhd",
    ]

    # Create separate build directory for this MAC config
    build_dir = project_root / "sim_build" / f"mac_{num_macs}"
    build_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # Build with specific MAC count
    runner.build(
        sources=sources,
        hdl_toplevel="cnn_training_system_real",
        build_dir=build_dir,
        build_args=["--std=08"],
        parameters={
            "NUM_MAC_UNITS": num_macs,
        },
    )

    # Run test
    runner.test(
        hdl_toplevel="cnn_training_system_real",
        test_args=["--std=08"],
        test_module="test_mac_experiment",
        waves=True,
    )

    elapsed = time.time() - start_time
    print(f"\nExperiment completed in {elapsed:.1f}s")

    # Copy results to central location
    results_file = build_dir / "experiment_results.json"
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)

        results["num_macs"] = num_macs
        results["time_slots"] = time_slots
        results["resource_pct"] = resource_pct
        results["elapsed_s"] = elapsed

        # Save to central results file
        central_results = project_root / "sim_build" / f"results_mac_{num_macs}.json"
        with open(central_results, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to: {central_results}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run single MAC experiment")
    parser.add_argument("--macs", type=int, default=2, choices=[1, 2, 4, 8],
                        help="Number of MAC units (default: 2)")
    args = parser.parse_args()

    run_experiment(args.macs)


if __name__ == "__main__":
    main()
