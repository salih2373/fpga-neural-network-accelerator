"""
MAC Distribution Experiment Test

This test is called by run_mac_experiments.py with different MAC configurations.
It measures:
  - Latency (cycles per training iteration)
  - Training accuracy
  - Loss convergence

Results are saved to experiment_results.json for analysis.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
import os
import json
from pathlib import Path

# Configuration (matches VHDL generics)
INPUT_LENGTH = 64
INPUT_CHANNELS = 1
CONV_OUTPUT_CH = 8
KERNEL_SIZE = 5
LINEAR_OUTPUT = 1
DATA_WIDTH = 16
WEIGHT_WIDTH = 16
FRAC_BITS = 8

# These are read at runtime from DUT or environment
# NUM_MAC_UNITS is variable in this experiment


def float_to_fixed(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    """Convert float to fixed-point integer (signed)"""
    max_val = 2**(width-1) - 1
    min_val = -2**(width-1)
    fixed = int(round(value * (2**frac_bits)))
    return max(min_val, min(max_val, fixed))


def fixed_to_float(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    """Convert fixed-point integer to float (signed)"""
    if value >= 2**(width-1):
        value -= 2**width
    return value / (2**frac_bits)


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.train_start.value = 0
    dut.train_sample_valid.value = 0
    dut.conv_kernel_we.value = 0
    dut.linear_weight_we.value = 0
    dut.linear_bias_we.value = 0

    for _ in range(10):
        await RisingEdge(dut.clk)

    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def load_conv_kernel(dut, kernels):
    """Load conv kernels."""
    for out_ch in range(kernels.shape[0]):
        for in_ch in range(kernels.shape[1]):
            for k_pos in range(kernels.shape[2]):
                dut.conv_kernel_we.value = 1
                dut.conv_kernel_data.value = float_to_fixed(kernels[out_ch, in_ch, k_pos])
                dut.conv_output_ch_addr.value = out_ch
                dut.conv_input_ch_addr.value = in_ch
                dut.conv_kernel_pos_addr.value = k_pos
                await RisingEdge(dut.clk)

    dut.conv_kernel_we.value = 0
    await RisingEdge(dut.clk)


async def load_linear_weights(dut, weights, biases):
    """Load linear layer weights and biases."""
    for out_idx in range(weights.shape[0]):
        for in_idx in range(weights.shape[1]):
            dut.linear_weight_we.value = 1
            dut.linear_weight_data.value = float_to_fixed(weights[out_idx, in_idx])
            dut.linear_weight_out_addr.value = out_idx
            dut.linear_weight_in_addr.value = in_idx
            await RisingEdge(dut.clk)

    dut.linear_weight_we.value = 0

    for out_idx in range(biases.shape[0]):
        dut.linear_bias_we.value = 1
        dut.linear_bias_data.value = float_to_fixed(biases[out_idx])
        dut.linear_bias_out_addr.value = out_idx
        await RisingEdge(dut.clk)

    dut.linear_bias_we.value = 0
    await RisingEdge(dut.clk)


async def run_training_iteration(dut, input_sequence, target):
    """
    Run a single training iteration and measure cycles.
    Returns: (prediction, loss, cycles)
    """
    if input_sequence.ndim == 1:
        input_sequence = input_sequence.reshape(-1, 1)

    target_fixed = float_to_fixed(target)
    dut.train_target.value = target_fixed

    # Count cycles from start to done
    cycle_count = 0

    # Start training
    dut.train_start.value = 1
    await RisingEdge(dut.clk)
    cycle_count += 1
    dut.train_start.value = 0

    # Wait for state to transition
    for _ in range(5):
        await RisingEdge(dut.clk)
        cycle_count += 1

    # Stream input samples
    for i in range(INPUT_LENGTH):
        dut.train_sample_valid.value = 1
        sample_fixed = float_to_fixed(input_sequence[i, 0])
        dut.train_sample.value = sample_fixed
        await RisingEdge(dut.clk)
        cycle_count += 1

    dut.train_sample_valid.value = 0

    # Wait for training to complete
    timeout = 15000  # Increased for slower MAC configs
    for i in range(timeout):
        await RisingEdge(dut.clk)
        cycle_count += 1

        if dut.train_done.value == 1:
            break

    prediction = fixed_to_float(int(dut.train_prediction.value))
    loss = fixed_to_float(int(dut.train_loss.value), frac_bits=8, width=32)

    return prediction, loss, cycle_count


def load_real_ecg_data():
    """Load preprocessed ECG5000 data."""
    data_dir = '/home/salih/PycharmProjects/cocotb_testing/data/ECG5000'

    X_train = np.load(os.path.join(data_dir, 'X_train_real.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train_real.npy'))

    return X_train, y_train


def initialize_weights_xavier(shape, gain=1.0):
    """Xavier initialization."""
    fan_in = np.prod(shape[1:])
    fan_out = shape[0]
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    return np.random.randn(*shape).astype(np.float32) * std


@cocotb.test()
async def test_mac_experiment(dut):
    """
    Run MAC distribution experiment.

    Measures latency, accuracy, and loss for the current MAC configuration.
    """
    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # Initialize weights
    np.random.seed(42)  # Same seed for all experiments

    conv_kernels = initialize_weights_xavier((CONV_OUTPUT_CH, INPUT_CHANNELS, KERNEL_SIZE), gain=0.3)
    await load_conv_kernel(dut, conv_kernels)

    linear_weights = initialize_weights_xavier((LINEAR_OUTPUT, CONV_OUTPUT_CH), gain=0.3)
    linear_biases = np.zeros(LINEAR_OUTPUT, dtype=np.float32)
    await load_linear_weights(dut, linear_weights, linear_biases)

    # Load real ECG data
    try:
        X_train, y_train = load_real_ecg_data()
        dut._log.info(f"Loaded ECG data: {X_train.shape}")
    except FileNotFoundError:
        dut._log.error("Real ECG data not found!")
        return

    # Experiment parameters
    num_epochs = 3
    samples_per_epoch = 20

    dut._log.info(f"Starting MAC experiment: {num_epochs} epochs, {samples_per_epoch} samples/epoch")

    # Collect metrics
    all_cycles = []
    loss_history = []
    acc_history = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_cycles = 0
        correct = 0

        # Shuffle indices
        indices = np.random.permutation(len(X_train))[:samples_per_epoch]

        for i in indices:
            x = X_train[i]
            y = float(y_train[i])

            prediction, loss, cycles = await run_training_iteration(dut, x, y)
            epoch_loss += loss
            epoch_cycles += cycles
            all_cycles.append(cycles)

            pred_class = 1 if prediction > 0.5 else 0
            if pred_class == int(y):
                correct += 1

        avg_loss = epoch_loss / samples_per_epoch
        avg_cycles = epoch_cycles / samples_per_epoch
        accuracy = correct / samples_per_epoch * 100

        loss_history.append(avg_loss)
        acc_history.append(accuracy)

        dut._log.info(f"Epoch {epoch}: loss={avg_loss:.4f}, acc={accuracy:.1f}%, cycles={avg_cycles:.0f}")

    # Calculate final metrics
    avg_iteration_cycles = np.mean(all_cycles)
    min_cycles = np.min(all_cycles)
    max_cycles = np.max(all_cycles)
    final_loss = loss_history[-1]
    final_accuracy = acc_history[-1]
    loss_reduction = (loss_history[0] - loss_history[-1]) / loss_history[0] * 100 if loss_history[0] > 0 else 0

    # Summary
    dut._log.info("="*50)
    dut._log.info("EXPERIMENT RESULTS")
    dut._log.info("="*50)
    dut._log.info(f"  Avg cycles/iteration: {avg_iteration_cycles:.0f}")
    dut._log.info(f"  Min/Max cycles: {min_cycles}/{max_cycles}")
    dut._log.info(f"  Final loss: {final_loss:.4f}")
    dut._log.info(f"  Final accuracy: {final_accuracy:.1f}%")
    dut._log.info(f"  Loss reduction: {loss_reduction:.1f}%")
    dut._log.info("="*50)

    # Save results to JSON
    results = {
        "avg_iteration_cycles": float(avg_iteration_cycles),
        "min_cycles": int(min_cycles),
        "max_cycles": int(max_cycles),
        "final_loss": float(final_loss),
        "final_accuracy": float(final_accuracy),
        "loss_reduction_pct": float(loss_reduction),
        "loss_history": [float(l) for l in loss_history],
        "acc_history": [float(a) for a in acc_history],
        "num_epochs": num_epochs,
        "samples_per_epoch": samples_per_epoch,
    }

    # Find the build directory (where the test is running from)
    # The results file path is relative to sim_build/mac_X/
    results_path = Path("experiment_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    dut._log.info(f"Results saved to: {results_path.absolute()}")


if __name__ == "__main__":
    print("Run with: python tests/run_mac_experiments.py")
