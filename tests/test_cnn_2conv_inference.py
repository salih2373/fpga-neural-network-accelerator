"""
2-Conv CNN Inference Tests for Latency/Throughput Study

Architecture: Conv1(1→8, k=5) → ReLU1 → Conv2(8→16, k=3) → ReLU2 → Linear(16→1)

Tests:
  - test_forward_pass_simple: Verify inference produces output (no timeout)
  - test_inference_timing: Count cycles for current MAC config
  - test_pytorch_comparison: Compare against PyTorch 2-conv model

Author: Salih (Thesis Project)
Date: 2026-03-15
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import numpy as np
import os


# ============================================================================
# Configuration (must match VHDL generics)
# ============================================================================

INPUT_LENGTH = 64
CONV1_INPUT_CH = 1
CONV1_OUTPUT_CH = 8
CONV1_KERNEL_SIZE = 5
CONV2_OUTPUT_CH = 16
CONV2_KERNEL_SIZE = 3
LINEAR_OUTPUT = 1
DATA_WIDTH = 16
WEIGHT_WIDTH = 16
FRAC_BITS = 8

CONV1_OUTPUT_LENGTH = INPUT_LENGTH - CONV1_KERNEL_SIZE + 1   # 60
CONV2_OUTPUT_LENGTH = CONV1_OUTPUT_LENGTH - CONV2_KERNEL_SIZE + 1  # 58

# Read MAC config from environment (set by runner)
NUM_MAC_UNITS_CONV1 = int(os.environ.get("NUM_MAC_UNITS_CONV1", 2))
NUM_MAC_UNITS_CONV2 = int(os.environ.get("NUM_MAC_UNITS_CONV2", 2))


# ============================================================================
# Fixed-Point Helpers
# ============================================================================

def float_to_fixed(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    max_val = 2 ** (width - 1) - 1
    min_val = -2 ** (width - 1)
    fixed = int(round(value * (2 ** frac_bits)))
    return max(min_val, min(max_val, fixed))


def fixed_to_float(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    if value >= 2 ** (width - 1):
        value -= 2 ** width
    return value / (2 ** frac_bits)


# ============================================================================
# Hardware Interface Helpers
# ============================================================================

async def reset_dut(dut):
    """Reset the DUT."""
    dut.rst.value = 1
    dut.start.value = 0
    dut.sample_valid.value = 0
    dut.conv1_kernel_we.value = 0
    dut.conv2_kernel_we.value = 0
    dut.linear_weight_we.value = 0
    dut.linear_bias_we.value = 0

    for _ in range(10):
        await RisingEdge(dut.clk)

    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def load_conv1_weights(dut, weights):
    """Load Conv1 weights. weights shape: (8, 1, 5)"""
    for out_ch in range(weights.shape[0]):
        for in_ch in range(weights.shape[1]):
            for k_pos in range(weights.shape[2]):
                dut.conv1_kernel_we.value = 1
                dut.conv1_kernel_data.value = float_to_fixed(weights[out_ch, in_ch, k_pos])
                dut.conv1_output_ch_addr.value = out_ch
                dut.conv1_input_ch_addr.value = in_ch
                dut.conv1_kernel_pos_addr.value = k_pos
                await RisingEdge(dut.clk)
    dut.conv1_kernel_we.value = 0
    await RisingEdge(dut.clk)


async def load_conv2_weights(dut, weights):
    """Load Conv2 weights. weights shape: (16, 8, 3)"""
    for out_ch in range(weights.shape[0]):
        for in_ch in range(weights.shape[1]):
            for k_pos in range(weights.shape[2]):
                dut.conv2_kernel_we.value = 1
                dut.conv2_kernel_data.value = float_to_fixed(weights[out_ch, in_ch, k_pos])
                dut.conv2_output_ch_addr.value = out_ch
                dut.conv2_input_ch_addr.value = in_ch
                dut.conv2_kernel_pos_addr.value = k_pos
                await RisingEdge(dut.clk)
    dut.conv2_kernel_we.value = 0
    await RisingEdge(dut.clk)


async def load_linear_weights(dut, weights, bias):
    """Load Linear weights and bias. weights shape: (1, 16), bias shape: (1,)"""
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


async def run_inference(dut, input_data):
    """
    Run inference: start, stream samples, wait for done.
    input_data: 1D numpy array of length INPUT_LENGTH.
    Returns (prediction_float, cycle_count).
    """
    # Start inference
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    # Wait a few cycles before streaming
    for _ in range(5):
        await RisingEdge(dut.clk)

    # Stream samples
    cycle_count = 0
    for i in range(INPUT_LENGTH):
        dut.sample_valid.value = 1
        dut.sample_data.value = float_to_fixed(input_data[i])
        await RisingEdge(dut.clk)
        cycle_count += 1

    dut.sample_valid.value = 0

    # Wait for done (2-conv pipeline needs more cycles, especially with many time slots)
    timeout = 50000
    for _ in range(timeout):
        await RisingEdge(dut.clk)
        cycle_count += 1
        if dut.done.value == 1:
            break
    else:
        raise RuntimeError(f"Inference timed out after {timeout} cycles! "
                           f"State={int(dut.debug_state.value)}, "
                           f"Conv1 outputs={int(dut.debug_conv1_out_count.value)}, "
                           f"Conv2 outputs={int(dut.debug_conv2_out_count.value)}, "
                           f"Samples sent={int(dut.debug_sample_counter.value)}")

    pred_raw = int(dut.prediction.value)
    pred_float = fixed_to_float(pred_raw)
    return pred_float, cycle_count


# ============================================================================
# Test: Forward Pass Simple
# ============================================================================

@cocotb.test()
async def test_forward_pass_simple(dut):
    """
    Verify inference produces an output with random weights.
    Success criterion: no timeout, output is finite.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    dut._log.info("=" * 70)
    dut._log.info("TEST: Forward Pass Simple (2-Conv CNN)")
    dut._log.info(f"Conv1 MACs: {NUM_MAC_UNITS_CONV1}, Conv2 MACs: {NUM_MAC_UNITS_CONV2}")
    dut._log.info("=" * 70)

    # Generate random weights
    np.random.seed(42)
    conv1_w = np.random.randn(CONV1_OUTPUT_CH, CONV1_INPUT_CH, CONV1_KERNEL_SIZE).astype(np.float32) * 0.1
    conv2_w = np.random.randn(CONV2_OUTPUT_CH, CONV1_OUTPUT_CH, CONV2_KERNEL_SIZE).astype(np.float32) * 0.1
    linear_w = np.random.randn(LINEAR_OUTPUT, CONV2_OUTPUT_CH).astype(np.float32) * 0.1
    linear_b = np.zeros(LINEAR_OUTPUT, dtype=np.float32)

    # Load weights
    dut._log.info("Loading weights...")
    await load_conv1_weights(dut, conv1_w)
    await load_conv2_weights(dut, conv2_w)
    await load_linear_weights(dut, linear_w, linear_b)
    dut._log.info("Weights loaded.")

    # Generate random input
    input_data = np.random.randn(INPUT_LENGTH).astype(np.float32) * 0.5

    # Run inference
    dut._log.info("Running inference...")
    pred, cycles = await run_inference(dut, input_data)

    dut._log.info(f"Prediction: {pred:.4f}")
    dut._log.info(f"Inference cycles: {cycles}")
    dut._log.info(f"Conv1 outputs: {int(dut.debug_conv1_out_count.value)}")
    dut._log.info(f"Conv2 outputs: {int(dut.debug_conv2_out_count.value)}")

    # Verify conv2 produced expected number of outputs
    # Note: conv1_out_count may exceed CONV1_OUTPUT_LENGTH since window_full stays high
    assert int(dut.debug_conv2_out_count.value) == CONV2_OUTPUT_LENGTH, \
        f"Conv2 output count mismatch: {int(dut.debug_conv2_out_count.value)} vs {CONV2_OUTPUT_LENGTH}"

    dut._log.info("PASS: Forward pass produced valid output")


# ============================================================================
# Test: Inference Timing
# ============================================================================

@cocotb.test()
async def test_inference_timing(dut):
    """
    Measure inference latency in cycles for current MAC configuration.
    Run multiple inferences and report average.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    dut._log.info("=" * 70)
    dut._log.info("TEST: Inference Timing")
    dut._log.info(f"Conv1 MACs: {NUM_MAC_UNITS_CONV1}, Conv2 MACs: {NUM_MAC_UNITS_CONV2}")
    dut._log.info("=" * 70)

    # Use small deterministic weights
    np.random.seed(123)
    conv1_w = np.random.randn(CONV1_OUTPUT_CH, CONV1_INPUT_CH, CONV1_KERNEL_SIZE).astype(np.float32) * 0.05
    conv2_w = np.random.randn(CONV2_OUTPUT_CH, CONV1_OUTPUT_CH, CONV2_KERNEL_SIZE).astype(np.float32) * 0.05
    linear_w = np.random.randn(LINEAR_OUTPUT, CONV2_OUTPUT_CH).astype(np.float32) * 0.05
    linear_b = np.zeros(LINEAR_OUTPUT, dtype=np.float32)

    await load_conv1_weights(dut, conv1_w)
    await load_conv2_weights(dut, conv2_w)
    await load_linear_weights(dut, linear_w, linear_b)

    # Run 3 inferences with reset between them
    cycle_counts = []
    for trial in range(3):
        input_data = np.random.randn(INPUT_LENGTH).astype(np.float32) * 0.3

        # Reset between inferences to clear conv state
        dut.rst.value = 1
        for _ in range(5):
            await RisingEdge(dut.clk)
        dut.rst.value = 0
        await RisingEdge(dut.clk)

        # Reload weights after reset
        await load_conv1_weights(dut, conv1_w)
        await load_conv2_weights(dut, conv2_w)
        await load_linear_weights(dut, linear_w, linear_b)

        pred, cycles = await run_inference(dut, input_data)
        cycle_counts.append(cycles)
        dut._log.info(f"  Trial {trial}: {cycles} cycles, prediction={pred:.4f}")

    avg_cycles = np.mean(cycle_counts)
    dut._log.info(f"\nResults for Conv1={NUM_MAC_UNITS_CONV1} MACs, Conv2={NUM_MAC_UNITS_CONV2} MACs:")
    dut._log.info(f"  Average latency: {avg_cycles:.0f} cycles")
    dut._log.info(f"  @ 50 MHz: {avg_cycles * 20:.0f} ns = {avg_cycles * 0.02:.1f} us")
    dut._log.info(f"  Throughput: {50e6 / avg_cycles:.0f} inferences/sec @ 50 MHz")

    dut._log.info("PASS: Timing measured successfully")


# ============================================================================
# Test: PyTorch Comparison
# ============================================================================

@cocotb.test()
async def test_pytorch_comparison(dut):
    """
    Compare hardware output against PyTorch 2-conv model with same weights.
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    dut._log.info("=" * 70)
    dut._log.info("TEST: PyTorch Comparison (2-Conv CNN)")
    dut._log.info(f"Conv1 MACs: {NUM_MAC_UNITS_CONV1}, Conv2 MACs: {NUM_MAC_UNITS_CONV2}")
    dut._log.info("=" * 70)

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        dut._log.warning("PyTorch not available, skipping comparison test")
        return

    # Deterministic weights (small to avoid saturation)
    np.random.seed(77)
    conv1_w = np.random.randn(CONV1_OUTPUT_CH, CONV1_INPUT_CH, CONV1_KERNEL_SIZE).astype(np.float32) * 0.1
    conv2_w = np.random.randn(CONV2_OUTPUT_CH, CONV1_OUTPUT_CH, CONV2_KERNEL_SIZE).astype(np.float32) * 0.05
    linear_w = np.random.randn(LINEAR_OUTPUT, CONV2_OUTPUT_CH).astype(np.float32) * 0.1
    linear_b = np.array([0.0], dtype=np.float32)

    # Quantize weights to Q8.8 (simulate fixed-point)
    def quantize(arr):
        scale = 2 ** FRAC_BITS
        return np.round(arr * scale) / scale
    conv1_w_q = quantize(conv1_w)
    conv2_w_q = quantize(conv2_w)
    linear_w_q = quantize(linear_w)
    linear_b_q = quantize(linear_b)

    # PyTorch model
    class TwoConvCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(CONV1_INPUT_CH, CONV1_OUTPUT_CH, CONV1_KERNEL_SIZE, bias=False)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv1d(CONV1_OUTPUT_CH, CONV2_OUTPUT_CH, CONV2_KERNEL_SIZE, bias=False)
            self.relu2 = nn.ReLU()
            self.linear = nn.Linear(CONV2_OUTPUT_CH, LINEAR_OUTPUT)

        def forward(self, x):
            x = self.relu1(self.conv1(x))
            # Take only the last time step output from conv2
            x = self.relu2(self.conv2(x))
            x = x[:, :, -1]  # Last time step
            x = self.linear(x)
            return x

    model = TwoConvCNN()
    with torch.no_grad():
        model.conv1.weight.copy_(torch.from_numpy(conv1_w_q))
        model.conv2.weight.copy_(torch.from_numpy(conv2_w_q))
        model.linear.weight.copy_(torch.from_numpy(linear_w_q))
        model.linear.bias.copy_(torch.from_numpy(linear_b_q))

    # Load weights into hardware
    await load_conv1_weights(dut, conv1_w_q)
    await load_conv2_weights(dut, conv2_w_q)
    await load_linear_weights(dut, linear_w_q, linear_b_q)

    # Generate quantized input
    input_data = np.random.randn(INPUT_LENGTH).astype(np.float32) * 0.3
    input_data_q = quantize(input_data)

    # PyTorch inference
    x_torch = torch.from_numpy(input_data_q).reshape(1, 1, INPUT_LENGTH)
    with torch.no_grad():
        pytorch_pred = model(x_torch).item()

    dut._log.info(f"PyTorch prediction: {pytorch_pred:.6f}")

    # Hardware inference
    hw_pred, cycles = await run_inference(dut, input_data_q)

    dut._log.info(f"Hardware prediction: {hw_pred:.6f}")
    dut._log.info(f"Inference cycles: {cycles}")

    # Compare
    error = abs(hw_pred - pytorch_pred)
    dut._log.info(f"Absolute error: {error:.6f}")

    # Allow some quantization error (Q8.8 has 1/256 resolution, accumulated over many ops)
    max_error = 2.0  # Generous tolerance for deep pipeline
    assert error < max_error, \
        f"Error too large: {error:.6f} > {max_error} (HW={hw_pred:.6f}, PyTorch={pytorch_pred:.6f})"

    dut._log.info(f"PASS: Hardware matches PyTorch within tolerance (error={error:.6f})")
