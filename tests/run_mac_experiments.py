"""
MAC Distribution Experiments for CNN Training System

Compares different MAC configurations for time-multiplexed CNN training:
  - 1 MAC:  Maximum resource savings, highest latency
  - 2 MACs: Good balance (current default)
  - 4 MACs: Lower latency, more resources
  - 8 MACs: Fully parallel (no time-multiplexing)

Metrics collected:
  - Training latency (simulation cycles)
  - Training accuracy on real ECG data
  - Loss convergence

For resource usage, run Vivado synthesis separately.

Usage:
    python tests/run_mac_experiments.py

Author: [Thesis Project]
Date: 2025-01-18
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_single_experiment(num_macs: int, num_epochs: int = 3, samples_per_epoch: int = 10):
    """
    Run a single MAC configuration experiment.

    Returns dict with results.
    """
    from cocotb_tools.runner import get_runner

    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    print(f"\n{'='*60}")
    print(f"Running experiment: NUM_MAC_UNITS = {num_macs}")
    print(f"{'='*60}")

    # Calculate expected time slots
    output_channels = 8
    time_slots = (output_channels + num_macs - 1) // num_macs
    resource_ratio = num_macs / output_channels * 100

    print(f"  Output channels: {output_channels}")
    print(f"  Time slots: {time_slots}")
    print(f"  Resource usage: {resource_ratio:.1f}% of fully parallel")

    runner = get_runner("ghdl")

    # Source files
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

    # Build with specific MAC count
    build_dir = project_root / "sim_build" / f"mac_{num_macs}"
    build_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    try:
        runner.build(
            sources=sources,
            hdl_toplevel="cnn_training_system_real",
            build_dir=build_dir,
            build_args=["--std=08"],
            parameters={
                "NUM_MAC_UNITS": num_macs,
            },
        )

        # Run the experiment test
        runner.test(
            hdl_toplevel="cnn_training_system_real",
            test_args=["--std=08"],
            test_module="test_mac_experiment",
            waves=True,
        )

        build_time = time.time() - start_time

        # Read results from output file (written by test)
        results_file = build_dir / "experiment_results.json"
        if results_file.exists():
            with open(results_file) as f:
                results = json.load(f)
        else:
            results = {"error": "No results file generated"}

        results["num_macs"] = num_macs
        results["time_slots"] = time_slots
        results["resource_ratio"] = resource_ratio
        results["build_time_s"] = build_time

        return results

    except Exception as e:
        return {
            "num_macs": num_macs,
            "time_slots": time_slots,
            "resource_ratio": resource_ratio,
            "error": str(e),
        }


def print_comparison_table(all_results: list):
    """Print a comparison table of all MAC configurations."""

    print("\n" + "="*80)
    print("MAC DISTRIBUTION EXPERIMENT RESULTS")
    print("="*80)

    # Header
    print(f"\n{'MACs':<6} {'Slots':<6} {'Resources':<10} {'Latency':<12} {'Loss':<10} {'Accuracy':<10}")
    print("-"*60)

    for r in all_results:
        if "error" in r:
            print(f"{r['num_macs']:<6} {r['time_slots']:<6} {r['resource_ratio']:.1f}%      ERROR: {r['error'][:30]}")
        else:
            latency = r.get('avg_iteration_cycles', 'N/A')
            loss = r.get('final_loss', 'N/A')
            acc = r.get('final_accuracy', 'N/A')

            if isinstance(latency, (int, float)):
                latency_str = f"{latency:.0f} cyc"
            else:
                latency_str = str(latency)

            if isinstance(loss, (int, float)):
                loss_str = f"{loss:.4f}"
            else:
                loss_str = str(loss)

            if isinstance(acc, (int, float)):
                acc_str = f"{acc:.1f}%"
            else:
                acc_str = str(acc)

            print(f"{r['num_macs']:<6} {r['time_slots']:<6} {r['resource_ratio']:.1f}%      {latency_str:<12} {loss_str:<10} {acc_str:<10}")

    print("-"*60)

    # Analysis
    if len(all_results) > 1 and all(("error" not in r) for r in all_results):
        max_macs = max(r['num_macs'] for r in all_results)
        min_macs = min(r['num_macs'] for r in all_results)

        max_result = next(r for r in all_results if r['num_macs'] == max_macs)
        min_result = next(r for r in all_results if r['num_macs'] == min_macs)

        if 'avg_iteration_cycles' in max_result and 'avg_iteration_cycles' in min_result:
            speedup = min_result['avg_iteration_cycles'] / max_result['avg_iteration_cycles']
            resource_savings = (1 - min_result['resource_ratio'] / 100) * 100

            print(f"\nKey Findings:")
            print(f"  - {max_macs} MACs vs {min_macs} MAC: {speedup:.2f}x speedup")
            print(f"  - {min_macs} MAC saves {resource_savings:.1f}% resources vs fully parallel")


def main():
    """Run all MAC distribution experiments."""

    print("="*60)
    print("MAC DISTRIBUTION EXPERIMENTS")
    print("CNN Training System for Real ECG5000")
    print("="*60)
    print(f"\nArchitecture: Conv1D(1→8, k=5) → ReLU → Linear(8→1)")
    print(f"Dataset: ECG5000 (64 samples, binary classification)")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # MAC configurations to test
    mac_configs = [1, 2, 4, 8]

    all_results = []

    for num_macs in mac_configs:
        result = run_single_experiment(num_macs)
        all_results.append(result)

        # Save intermediate results
        results_file = project_root / "sim_build" / "mac_experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)

    # Print comparison
    print_comparison_table(all_results)

    # Save final results
    final_results = {
        "timestamp": datetime.now().isoformat(),
        "architecture": "Conv1D(1→8, k=5) → ReLU → Linear(8→1)",
        "dataset": "ECG5000",
        "input_length": 64,
        "experiments": all_results,
    }

    results_file = project_root / "sim_build" / "mac_experiment_results.json"
    with open(results_file, 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
