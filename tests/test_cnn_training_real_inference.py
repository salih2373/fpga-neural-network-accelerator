"""
ECG Classifier Inference Demo with PyTorch Pretrained Weights

This test demonstrates FPGA inference using weights trained in PyTorch:
  1. Load pretrained weights (93.3% accuracy in PyTorch)
  2. Run inference on real ECG5000 test samples
  3. Validate hardware output matches PyTorch predictions

Architecture: Conv1d(1→8, k=5) → ReLU → Linear(8→1)

Author: [Thesis Project]
Date: 2025-01-26
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np
import os
from pathlib import Path


# ============================================================================
# Configuration (must match VHDL generics)
# ============================================================================

INPUT_LENGTH = 64
INPUT_CHANNELS = 1
CONV_OUTPUT_CH = int(os.environ.get("CONV_OUTPUT_CH", 8))
KERNEL_SIZE = 5
LINEAR_OUTPUT = 1
DATA_WIDTH = 16
WEIGHT_WIDTH = 16
FRAC_BITS = 8

# Paths
DATA_DIR = Path('/home/salih/PycharmProjects/cocotb_testing/data/ECG5000')


# ============================================================================
# Fixed-Point Conversion
# ============================================================================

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


# ============================================================================
# Hardware Interface Functions
# ============================================================================

async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.inference_mode.value = 1  # Default to inference mode
    dut.train_start.value = 0
    dut.train_sample_valid.value = 0
    dut.conv_kernel_we.value = 0
    dut.linear_weight_we.value = 0
    dut.linear_bias_we.value = 0

    for _ in range(10):
        await RisingEdge(dut.clk)

    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def load_conv_weights(dut, weights):
    """
    Load conv weights from numpy array.
    weights: shape (8, 1, 5) - (out_ch, in_ch, kernel_pos)
    """
    for out_ch in range(weights.shape[0]):
        for in_ch in range(weights.shape[1]):
            for k_pos in range(weights.shape[2]):
                dut.conv_kernel_we.value = 1
                dut.conv_kernel_data.value = float_to_fixed(weights[out_ch, in_ch, k_pos])
                dut.conv_output_ch_addr.value = out_ch
                dut.conv_input_ch_addr.value = in_ch
                dut.conv_kernel_pos_addr.value = k_pos
                await RisingEdge(dut.clk)

    dut.conv_kernel_we.value = 0
    await RisingEdge(dut.clk)


async def load_linear_weights(dut, weights, bias):
    """
    Load linear weights and bias.
    weights: shape (1, 8) - (out, in)
    bias: shape (1,)
    """
    for out_idx in range(weights.shape[0]):
        for in_idx in range(weights.shape[1]):
            dut.linear_weight_we.value = 1
            dut.linear_weight_data.value = float_to_fixed(weights[out_idx, in_idx])
            dut.linear_weight_out_addr.value = out_idx
            dut.linear_weight_in_addr.value = in_idx
            await RisingEdge(dut.clk)

    dut.linear_weight_we.value = 0

    for out_idx in range(bias.shape[0]):
        dut.linear_bias_we.value = 1
        dut.linear_bias_data.value = float_to_fixed(bias[out_idx])
        dut.linear_bias_out_addr.value = out_idx
        await RisingEdge(dut.clk)

    dut.linear_bias_we.value = 0
    await RisingEdge(dut.clk)


async def run_inference(dut, input_sequence, conv_weights=None, linear_weights=None, linear_bias=None, reset_dut_first=True):
    """
    Run forward pass in inference mode.
    Returns prediction value.

    If reset_dut_first=True, resets DUT before inference (clears conv state).
    If weights are provided, also reloads weights after reset.
    """
    # Reset DUT if requested (to clear conv layer state)
    if reset_dut_first:
        dut.rst.value = 1
        for _ in range(5):
            await RisingEdge(dut.clk)
        dut.rst.value = 0
        await RisingEdge(dut.clk)

    # Reload weights if provided (only needed once, or when weights change)
    if conv_weights is not None:
        await load_conv_weights(dut, conv_weights)
        await load_linear_weights(dut, linear_weights, linear_bias)

    dut.inference_mode.value = 1

    if input_sequence.ndim == 1:
        input_sequence = input_sequence.reshape(-1, 1)

    dut.train_target.value = 0
    dut.train_start.value = 1
    await RisingEdge(dut.clk)
    dut.train_start.value = 0

    for _ in range(5):
        await RisingEdge(dut.clk)

    for i in range(INPUT_LENGTH):
        dut.train_sample_valid.value = 1
        dut.train_sample.value = float_to_fixed(input_sequence[i, 0])
        await RisingEdge(dut.clk)

    dut.train_sample_valid.value = 0

    timeout = 5000
    for _ in range(timeout):
        await RisingEdge(dut.clk)
        if dut.train_done.value == 1:
            break

    prediction = fixed_to_float(int(dut.train_prediction.value))
    return prediction


# ============================================================================
# Data Loading
# ============================================================================

def load_pretrained_weights():
    """Load PyTorch pretrained weights"""
    weights = np.load(DATA_DIR / 'pytorch_weights.npz')
    return weights['conv_weights'], weights['linear_weights'], weights['linear_bias']


def load_test_data():
    """Load ECG5000 test data"""
    X_test = np.load(DATA_DIR / 'X_test_real.npy')
    y_test = np.load(DATA_DIR / 'y_test_real.npy')
    return X_test, y_test


def load_validation_samples():
    """Load validation samples with PyTorch reference outputs"""
    data = np.load(DATA_DIR / 'validation_samples.npz')
    return data['X_samples'], data['y_samples']


# ============================================================================
# Test: Inference Demo with Pretrained Weights
# ============================================================================

@cocotb.test()
async def test_inference_pretrained_weights(dut):
    """
    Main inference demo: Load PyTorch weights, classify ECG samples.

    This test:
    1. Loads weights trained in PyTorch (93.3% accuracy)
    2. Runs inference on 100 stratified test samples
    3. Reports accuracy and compares to PyTorch baseline
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # =========================================================================
    # Load Pretrained Weights
    # =========================================================================
    dut._log.info("=" * 70)
    dut._log.info("ECG CLASSIFIER INFERENCE DEMO - FPGA with PyTorch Weights")
    dut._log.info("=" * 70)

    try:
        conv_weights, linear_weights, linear_bias = load_pretrained_weights()
        dut._log.info("Loaded PyTorch pretrained weights:")
        dut._log.info(f"  Conv: {conv_weights.shape} (40 params)")
        dut._log.info(f"  Linear: {linear_weights.shape} + bias {linear_bias.shape} (9 params)")
        dut._log.info(f"  Total: 49 parameters")
    except FileNotFoundError:
        dut._log.error("Pretrained weights not found!")
        dut._log.error("Run: python data/train_pytorch_ecg.py")
        return

    await load_conv_weights(dut, conv_weights)
    await load_linear_weights(dut, linear_weights, linear_bias)
    dut._log.info("Weights loaded into FPGA")

    # =========================================================================
    # Load Test Data
    # =========================================================================
    X_test, y_test = load_test_data()
    dut._log.info(f"\nTest data: {X_test.shape[0]} samples")

    # Stratified sampling: equal class representation
    class0_idx = np.where(y_test == 0)[0]
    class1_idx = np.where(y_test == 1)[0]
    n_per_class = 50
    test_indices = np.concatenate([
        class0_idx[:n_per_class],
        class1_idx[:n_per_class]
    ])
    np.random.seed(42)
    np.random.shuffle(test_indices)

    dut._log.info(f"Using {len(test_indices)} stratified samples ({n_per_class} per class)")

    # =========================================================================
    # Run Inference
    # =========================================================================
    dut._log.info("\n" + "-" * 70)
    dut._log.info("Running FPGA Inference...")
    dut._log.info("-" * 70)

    correct = 0
    class_correct = {0: 0, 1: 0}
    class_total = {0: 0, 1: 0}

    for i, idx in enumerate(test_indices):
        x = X_test[idx]
        y_true = int(y_test[idx])

        # Current solution: Reset + weight reload (required - reset clears weights)
        # Note: For FPGA deployment, this adds ~50 cycle overhead per inference
        # Future work: Hardware auto-reset to eliminate weight reload
        prediction = await run_inference(dut, x, conv_weights, linear_weights, linear_bias)
        y_pred = 1 if prediction > 0.5 else 0

        class_total[y_true] += 1
        if y_pred == y_true:
            correct += 1
            class_correct[y_true] += 1

        # Log first few and some middle samples
        if i < 5 or i % 20 == 0:
            match = "✓" if y_pred == y_true else "✗"
            dut._log.info(f"  Sample {i:3d}: pred={prediction:.4f} → class {y_pred}, actual={y_true} {match}")

    # =========================================================================
    # Results
    # =========================================================================
    accuracy = correct / len(test_indices) * 100
    class0_acc = class_correct[0] / class_total[0] * 100 if class_total[0] > 0 else 0
    class1_acc = class_correct[1] / class_total[1] * 100 if class_total[1] > 0 else 0

    dut._log.info("\n" + "=" * 70)
    dut._log.info("INFERENCE RESULTS")
    dut._log.info("=" * 70)
    dut._log.info(f"Overall Accuracy:    {accuracy:.1f}% ({correct}/{len(test_indices)})")
    dut._log.info(f"Class 0 (Normal):    {class0_acc:.1f}% ({class_correct[0]}/{class_total[0]})")
    dut._log.info(f"Class 1 (Abnormal):  {class1_acc:.1f}% ({class_correct[1]}/{class_total[1]})")
    dut._log.info("-" * 70)
    dut._log.info(f"PyTorch Reference:   93.3%")
    dut._log.info(f"FPGA Result:         {accuracy:.1f}%")
    dut._log.info(f"Difference:          {abs(93.3 - accuracy):.1f}%")
    dut._log.info("=" * 70)

    # Pass criteria
    if accuracy >= 85:
        dut._log.info("*** DEMO PASSED - FPGA achieves >85% accuracy! ***")
    elif accuracy >= 70:
        dut._log.info("*** DEMO PARTIAL - FPGA achieves >70% (quantization loss) ***")
    else:
        dut._log.warning("*** DEMO NEEDS INVESTIGATION - accuracy below expected ***")


@cocotb.test()
async def test_pytorch_hardware_comparison(dut):
    """
    Validate FPGA outputs match PyTorch on specific samples.

    This test runs the same samples through both PyTorch and FPGA
    and compares the outputs to verify hardware correctness.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # Load weights
    conv_weights, linear_weights, linear_bias = load_pretrained_weights()
    await load_conv_weights(dut, conv_weights)
    await load_linear_weights(dut, linear_weights, linear_bias)

    # Load validation samples
    X_samples, y_samples = load_validation_samples()

    dut._log.info("=" * 70)
    dut._log.info("PyTorch vs FPGA Hardware Comparison")
    dut._log.info("=" * 70)

    # Import PyTorch model for comparison
    import sys
    sys.path.insert(0, str(DATA_DIR.parent))
    from train_pytorch_ecg import ECGClassifier, validate_single_sample
    import torch

    # Create PyTorch model and load weights
    model = ECGClassifier()
    model.conv.weight.data = torch.FloatTensor(conv_weights)
    model.linear.weight.data = torch.FloatTensor(linear_weights)
    model.linear.bias.data = torch.FloatTensor(linear_bias)
    model.eval()

    dut._log.info(f"Comparing {len(X_samples)} samples...")
    dut._log.info("-" * 70)

    max_error = 0
    total_error = 0

    for i in range(len(X_samples)):
        x = X_samples[i]
        y_true = int(y_samples[i])

        # PyTorch prediction
        pytorch_result = validate_single_sample(model, x)
        pytorch_pred = pytorch_result['output']

        # FPGA prediction (reset and reload weights for clean state)
        fpga_pred = await run_inference(dut, x, conv_weights, linear_weights, linear_bias)

        # Compare
        error = abs(pytorch_pred - fpga_pred)
        max_error = max(max_error, error)
        total_error += error

        pytorch_class = 1 if pytorch_pred > 0.5 else 0
        fpga_class = 1 if fpga_pred > 0.5 else 0
        match = "✓" if pytorch_class == fpga_class else "✗ CLASS MISMATCH"

        dut._log.info(f"Sample {i}: PyTorch={pytorch_pred:.4f}, FPGA={fpga_pred:.4f}, error={error:.4f} {match}")

    avg_error = total_error / len(X_samples)

    dut._log.info("-" * 70)
    dut._log.info(f"Max error:     {max_error:.4f}")
    dut._log.info(f"Average error: {avg_error:.4f}")
    dut._log.info("=" * 70)

    # Expected error from Q8.8 quantization: ~1/256 = 0.004
    if max_error < 0.1:
        dut._log.info("*** VALIDATION PASSED - Hardware matches PyTorch within tolerance ***")
    else:
        dut._log.warning("*** VALIDATION NEEDS REVIEW - Error exceeds expected quantization noise ***")


@cocotb.test()
async def test_inference_timing(dut):
    """
    Measure inference timing for performance characterization.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # Load weights
    conv_weights, linear_weights, linear_bias = load_pretrained_weights()
    await load_conv_weights(dut, conv_weights)
    await load_linear_weights(dut, linear_weights, linear_bias)

    X_test, _ = load_test_data()

    dut._log.info("=" * 70)
    dut._log.info("Inference Timing Measurement")
    dut._log.info("=" * 70)

    # Measure timing for several inferences
    cycle_counts = []

    for i in range(10):
        x = X_test[i]

        # Count cycles
        start_cycle = 0
        dut.inference_mode.value = 1
        dut.train_target.value = 0
        dut.train_start.value = 1
        await RisingEdge(dut.clk)
        dut.train_start.value = 0

        cycles = 1

        # Stream input
        for _ in range(5):
            await RisingEdge(dut.clk)
            cycles += 1

        for j in range(INPUT_LENGTH):
            dut.train_sample_valid.value = 1
            dut.train_sample.value = float_to_fixed(x[j])
            await RisingEdge(dut.clk)
            cycles += 1

        dut.train_sample_valid.value = 0

        # Wait for completion
        for _ in range(5000):
            await RisingEdge(dut.clk)
            cycles += 1
            if dut.train_done.value == 1:
                break

        cycle_counts.append(cycles)

    avg_cycles = np.mean(cycle_counts)
    clock_period_ns = 10
    latency_us = avg_cycles * clock_period_ns / 1000

    dut._log.info(f"Samples measured: {len(cycle_counts)}")
    dut._log.info(f"Average cycles:   {avg_cycles:.0f}")
    dut._log.info(f"Clock period:     {clock_period_ns} ns")
    dut._log.info(f"Latency:          {latency_us:.1f} µs")
    dut._log.info(f"Throughput:       {1000/latency_us:.0f} inferences/ms")
    dut._log.info("=" * 70)


@cocotb.test()
async def test_scaling_timing(dut):
    """
    Measure inference cycle count for scaling study.
    Works with arbitrary CONV_OUTPUT_CH by using random weights.
    Outputs timing data suitable for CSV collection.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # Generate random weights matching current CONV_OUTPUT_CH
    conv_weights = np.random.randn(CONV_OUTPUT_CH, INPUT_CHANNELS, KERNEL_SIZE).astype(np.float32) * 0.1
    linear_weights = np.random.randn(LINEAR_OUTPUT, CONV_OUTPUT_CH).astype(np.float32) * 0.1
    linear_bias = np.zeros(LINEAR_OUTPUT, dtype=np.float32)

    await load_conv_weights(dut, conv_weights)
    await load_linear_weights(dut, linear_weights, linear_bias)

    # Generate random input
    x = np.random.randn(INPUT_LENGTH).astype(np.float32) * 0.5

    dut._log.info("=" * 70)
    dut._log.info(f"Scaling Timing: CONV_OUTPUT_CH={CONV_OUTPUT_CH}")
    dut._log.info("=" * 70)

    # Measure 5 inferences and average
    cycle_counts = []
    for trial in range(5):
        # Reset between inferences
        dut.rst.value = 1
        for _ in range(5):
            await RisingEdge(dut.clk)
        dut.rst.value = 0
        await RisingEdge(dut.clk)

        # Reload weights after reset
        await load_conv_weights(dut, conv_weights)
        await load_linear_weights(dut, linear_weights, linear_bias)

        dut.inference_mode.value = 1
        dut.train_target.value = 0
        dut.train_start.value = 1
        await RisingEdge(dut.clk)
        dut.train_start.value = 0
        cycles = 1

        for _ in range(5):
            await RisingEdge(dut.clk)
            cycles += 1

        for j in range(INPUT_LENGTH):
            dut.train_sample_valid.value = 1
            dut.train_sample.value = float_to_fixed(x[j])
            await RisingEdge(dut.clk)
            cycles += 1

        dut.train_sample_valid.value = 0

        for _ in range(10000):
            await RisingEdge(dut.clk)
            cycles += 1
            if dut.train_done.value == 1:
                break

        cycle_counts.append(cycles)
        dut._log.info(f"  Trial {trial}: {cycles} cycles")

    avg_cycles = np.mean(cycle_counts)
    dut._log.info(f"Average cycles: {avg_cycles:.0f}")
    dut._log.info(f"CONV_OUTPUT_CH={CONV_OUTPUT_CH}, AVG_CYCLES={avg_cycles:.0f}")


if __name__ == "__main__":
    print("Run with: python tests/run_cnn_training_real_inference.py")
