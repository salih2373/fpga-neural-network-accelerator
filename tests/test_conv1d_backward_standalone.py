"""
CocoTB test for conv1d_backward.vhd (standalone backward module).

Tests the VHDL implementation of conv1d backward pass as a separate module.
This module receives saved window data and kernel weights externally,
enabling clean separation from the forward pass.
"""

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles
from cocotb.clock import Clock
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False


class Conv1DBackwardTestbench:
    """Testbench for standalone conv1d backward module."""

    def __init__(self, dut):
        self.dut = dut

        # Configuration
        self.INPUT_CHANNELS = 2
        self.OUTPUT_CHANNELS = 5
        self.KERNEL_SIZE = 3
        self.NUM_MAC_UNITS = 2
        self.GRAD_INPUT_SIZE = self.INPUT_CHANNELS * self.KERNEL_SIZE

        # Q8.8 precision
        self.INPUT_WIDTH = 16
        self.KERNEL_WIDTH = 16
        self.OUTPUT_WIDTH = 16
        self.FRAC_BITS = 8

    def to_fixed(self, value, width=16, frac_bits=8):
        """Convert float to fixed-point."""
        scaled = int(round(value * (2 ** frac_bits)))
        max_val = (1 << (width - 1)) - 1
        min_val = -(1 << (width - 1))
        scaled = max(min_val, min(max_val, scaled))
        if scaled < 0:
            scaled = (1 << width) + scaled
        return scaled & ((1 << width) - 1)

    def from_fixed(self, fixed_val, width=16, frac_bits=8):
        """Convert fixed-point to float."""
        if fixed_val >= (1 << (width - 1)):
            fixed_val -= (1 << width)
        return fixed_val / (2 ** frac_bits)

    async def reset(self):
        """Reset the DUT."""
        self.dut.rst.value = 1
        self.dut.kernel_we.value = 0
        self.dut.window_valid.value = 0
        self.dut.backward_trigger.value = 0
        self.dut.grad_output_valid.value = 0
        await ClockCycles(self.dut.clk, 5)
        self.dut.rst.value = 0
        await ClockCycles(self.dut.clk, 2)

    async def load_kernels(self, kernels):
        """Load kernel coefficients."""
        for out_ch in range(self.OUTPUT_CHANNELS):
            for in_ch in range(self.INPUT_CHANNELS):
                for pos in range(self.KERNEL_SIZE):
                    fixed_val = self.to_fixed(kernels[out_ch][in_ch][pos])
                    self.dut.output_ch_addr.value = out_ch
                    self.dut.input_ch_addr.value = in_ch
                    self.dut.kernel_pos_addr.value = pos
                    self.dut.kernel_coeff.value = fixed_val
                    self.dut.kernel_we.value = 1
                    await RisingEdge(self.dut.clk)
        self.dut.kernel_we.value = 0
        await RisingEdge(self.dut.clk)

    async def send_window_data(self, window_data):
        """Send window data (simulating forward pass output).

        window_data: [KERNEL_SIZE][INPUT_CHANNELS] - the saved window
        """
        # Flatten to vector: [in_ch * KERNEL_SIZE + k]
        concat_window = 0
        for in_ch in range(self.INPUT_CHANNELS):
            for k in range(self.KERNEL_SIZE):
                flat_idx = in_ch * self.KERNEL_SIZE + k
                fixed_val = self.to_fixed(window_data[k][in_ch])
                concat_window |= (fixed_val << (flat_idx * self.INPUT_WIDTH))

        self.dut.window_data_vector.value = concat_window
        self.dut.window_valid.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.window_valid.value = 0
        await RisingEdge(self.dut.clk)

    async def run_backward_pass(self, grad_output):
        """Run backward pass and collect gradients."""
        # Wait for backward_ready
        timeout = 0
        while self.dut.backward_ready.value == 0:
            await RisingEdge(self.dut.clk)
            timeout += 1
            if timeout > 100:
                raise Exception("Timeout waiting for backward_ready")

        # Send grad_output
        concat_grad = 0
        for ch in range(self.OUTPUT_CHANNELS):
            fixed_val = self.to_fixed(grad_output[ch])
            concat_grad |= (fixed_val << (ch * self.OUTPUT_WIDTH))

        self.dut.grad_output_vector.value = concat_grad
        self.dut.grad_output_valid.value = 1
        self.dut.backward_trigger.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.backward_trigger.value = 0
        self.dut.grad_output_valid.value = 0

        # Wait for grad_input_valid
        timeout = 0
        while self.dut.grad_input_valid.value == 0:
            await RisingEdge(self.dut.clk)
            timeout += 1
            if timeout > 500:
                raise Exception("Timeout waiting for grad_input_valid")

        # Read grad_input (flattened: in_ch * KERNEL_SIZE values)
        grad_input_raw = int(self.dut.grad_input_vector.value)
        grad_input = []
        for i in range(self.GRAD_INPUT_SIZE):
            val_raw = (grad_input_raw >> (i * self.OUTPUT_WIDTH)) & ((1 << self.OUTPUT_WIDTH) - 1)
            grad_input.append(self.from_fixed(val_raw))

        # Read grad_bias
        grad_bias_raw = int(self.dut.grad_bias_vector.value)
        grad_bias = []
        for ch in range(self.OUTPUT_CHANNELS):
            val_raw = (grad_bias_raw >> (ch * self.OUTPUT_WIDTH)) & ((1 << self.OUTPUT_WIDTH) - 1)
            grad_bias.append(self.from_fixed(val_raw))

        # Collect grad_weight (streamed)
        grad_weight = [[[0.0] * self.KERNEL_SIZE for _ in range(self.INPUT_CHANNELS)]
                       for _ in range(self.OUTPUT_CHANNELS)]

        total_weights = self.OUTPUT_CHANNELS * self.INPUT_CHANNELS * self.KERNEL_SIZE
        collected = 0

        while collected < total_weights:
            await RisingEdge(self.dut.clk)
            if self.dut.grad_weight_valid.value == 1:
                out_addr = int(self.dut.grad_weight_out_addr.value)
                in_addr = int(self.dut.grad_weight_in_addr.value)
                pos_addr = int(self.dut.grad_weight_pos_addr.value)
                data_raw = int(self.dut.grad_weight_data.value)
                grad_weight[out_addr][in_addr][pos_addr] = self.from_fixed(data_raw)
                collected += 1

            timeout += 1
            if timeout > 1000:
                raise Exception(f"Timeout collecting grad_weight ({collected}/{total_weights})")

        return grad_input, grad_weight, grad_bias

    def compute_golden_backward(self, grad_output, window_data, kernels):
        """Compute golden backward pass."""
        # grad_input[k][in_ch] = Σ(grad_output[out_ch] × W[out_ch][in_ch][k])
        # Stored as: grad_input[in_ch * KERNEL_SIZE + k]
        grad_input = []
        for in_ch in range(self.INPUT_CHANNELS):
            for k in range(self.KERNEL_SIZE):
                acc = 0.0
                for out_ch in range(self.OUTPUT_CHANNELS):
                    acc += grad_output[out_ch] * kernels[out_ch][in_ch][k]
                grad_input.append(acc)

        # grad_weight[out_ch][in_ch][k] = grad_output[out_ch] × window[k][in_ch]
        grad_weight = [[[0.0] * self.KERNEL_SIZE for _ in range(self.INPUT_CHANNELS)]
                       for _ in range(self.OUTPUT_CHANNELS)]
        for out_ch in range(self.OUTPUT_CHANNELS):
            for in_ch in range(self.INPUT_CHANNELS):
                for k in range(self.KERNEL_SIZE):
                    grad_weight[out_ch][in_ch][k] = grad_output[out_ch] * window_data[k][in_ch]

        # grad_bias = grad_output (passthrough)
        grad_bias = list(grad_output)

        return grad_input, grad_weight, grad_bias


@cocotb.test()
async def test_backward_simple(dut):
    """Test 1: Simple backward pass test."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DBackwardTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 1: Simple Backward Pass (Standalone Module)")
    cocotb.log.info("=" * 60)

    # Simple kernels
    kernels = [
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        [[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    ]

    window_data = [
        [1.0, 0.5],
        [2.0, 0.0],
        [0.0, 1.0],
    ]

    # Load kernels
    await tb.load_kernels(kernels)
    cocotb.log.info("Kernels loaded")

    # Send window data (simulating forward pass output)
    await tb.send_window_data(window_data)
    cocotb.log.info("Window data sent")

    # Simple grad_output: all 1.0
    grad_output = [1.0, 1.0, 1.0, 1.0, 1.0]

    # Run backward pass
    hw_grad_input, hw_grad_weight, hw_grad_bias = await tb.run_backward_pass(grad_output)

    # Compute golden
    golden_grad_input, golden_grad_weight, golden_grad_bias = tb.compute_golden_backward(
        grad_output, window_data, kernels)

    # Compare grad_input
    cocotb.log.info("\n--- grad_input comparison ---")
    max_error = 0
    for i, (hw, golden) in enumerate(zip(hw_grad_input, golden_grad_input)):
        error = abs(hw - golden)
        max_error = max(max_error, error)
        in_ch = i // tb.KERNEL_SIZE
        k = i % tb.KERNEL_SIZE
        cocotb.log.info(f"  [{in_ch}][{k}]: HW={hw:.4f}, Golden={golden:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"grad_input error too large: {max_error}"
    cocotb.log.info(f"Max grad_input error: {max_error:.6f}")

    # Compare grad_bias
    cocotb.log.info("\n--- grad_bias comparison ---")
    max_error = 0
    for i, (hw, golden) in enumerate(zip(hw_grad_bias, golden_grad_bias)):
        error = abs(hw - golden)
        max_error = max(max_error, error)
        cocotb.log.info(f"  [{i}]: HW={hw:.4f}, Golden={golden:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"grad_bias error too large: {max_error}"
    cocotb.log.info(f"Max grad_bias error: {max_error:.6f}")

    # Compare grad_weight (sample)
    cocotb.log.info("\n--- grad_weight comparison (sample) ---")
    max_error = 0
    for out_ch in range(min(2, tb.OUTPUT_CHANNELS)):
        for in_ch in range(tb.INPUT_CHANNELS):
            for k in range(tb.KERNEL_SIZE):
                hw = hw_grad_weight[out_ch][in_ch][k]
                golden = golden_grad_weight[out_ch][in_ch][k]
                error = abs(hw - golden)
                max_error = max(max_error, error)
                cocotb.log.info(f"  [{out_ch}][{in_ch}][{k}]: HW={hw:.4f}, Golden={golden:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"grad_weight error too large: {max_error}"
    cocotb.log.info(f"Max grad_weight error: {max_error:.6f}")

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 1 PASSED: Simple backward pass works")
    cocotb.log.info("=" * 60)


@cocotb.test()
async def test_backward_pytorch_validation(dut):
    """Test 2: Validate backward pass against PyTorch."""
    if not PYTORCH_AVAILABLE:
        cocotb.log.warning("PyTorch not available - skipping test")
        return

    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DBackwardTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 2: PyTorch Validation (Standalone Module)")
    cocotb.log.info("=" * 60)

    # Random but reproducible kernels
    np.random.seed(42)
    kernels = np.random.uniform(-1.0, 1.0, (tb.OUTPUT_CHANNELS, tb.INPUT_CHANNELS, tb.KERNEL_SIZE))
    kernels = np.round(kernels * 16) / 16  # Quantize
    kernels = kernels.tolist()

    window_data = [
        [0.75, -0.5],
        [1.0, 0.25],
        [-0.25, 0.5],
    ]

    await tb.load_kernels(kernels)
    await tb.send_window_data(window_data)

    # Realistic grad_output
    grad_output = [0.5, -0.25, 1.0, -0.5, 0.75]

    # Run backward pass
    hw_grad_input, hw_grad_weight, hw_grad_bias = await tb.run_backward_pass(grad_output)

    # Compute with PyTorch
    window_np = np.array(window_data)
    window_tensor = torch.tensor(window_np.T, dtype=torch.float32).unsqueeze(0)
    window_tensor.requires_grad = True

    kernels_np = np.array(kernels)
    weight_tensor = torch.tensor(kernels_np, dtype=torch.float32)
    weight_tensor.requires_grad = True

    bias_tensor = torch.zeros(tb.OUTPUT_CHANNELS, requires_grad=True)

    output = F.conv1d(window_tensor, weight_tensor, bias_tensor)
    grad_output_tensor = torch.tensor(grad_output, dtype=torch.float32).view(1, -1, 1)
    output.backward(grad_output_tensor)

    pytorch_grad_input = window_tensor.grad.squeeze(0).T.numpy().flatten()
    pytorch_grad_weight = weight_tensor.grad.numpy()
    pytorch_grad_bias = bias_tensor.grad.numpy()

    # Compare
    cocotb.log.info("\n--- grad_input comparison with PyTorch ---")
    max_error = 0
    for i in range(len(hw_grad_input)):
        in_ch = i // tb.KERNEL_SIZE
        k = i % tb.KERNEL_SIZE
        pytorch_idx = k * tb.INPUT_CHANNELS + in_ch
        hw = hw_grad_input[i]
        pytorch = pytorch_grad_input[pytorch_idx] if pytorch_idx < len(pytorch_grad_input) else 0
        error = abs(hw - pytorch)
        max_error = max(max_error, error)
        cocotb.log.info(f"  [{in_ch}][{k}]: HW={hw:.4f}, PyTorch={pytorch:.4f}, Error={error:.4f}")

    cocotb.log.info(f"Max grad_input error: {max_error:.6f}")
    assert max_error < 0.2, f"grad_input error too large vs PyTorch: {max_error}"
    cocotb.log.info("grad_input matches PyTorch")

    cocotb.log.info("\n--- grad_weight comparison with PyTorch ---")
    max_error = 0
    for out_ch in range(tb.OUTPUT_CHANNELS):
        for in_ch in range(tb.INPUT_CHANNELS):
            for k in range(tb.KERNEL_SIZE):
                hw = hw_grad_weight[out_ch][in_ch][k]
                pytorch = pytorch_grad_weight[out_ch][in_ch][k]
                error = abs(hw - pytorch)
                max_error = max(max_error, error)

    cocotb.log.info(f"Max grad_weight error: {max_error:.6f}")
    assert max_error < 0.2, f"grad_weight error too large vs PyTorch: {max_error}"
    cocotb.log.info("grad_weight matches PyTorch")

    cocotb.log.info("\n--- grad_bias comparison with PyTorch ---")
    max_error = 0
    for i in range(tb.OUTPUT_CHANNELS):
        hw = hw_grad_bias[i]
        pytorch = pytorch_grad_bias[i]
        error = abs(hw - pytorch)
        max_error = max(max_error, error)

    cocotb.log.info(f"Max grad_bias error: {max_error:.6f}")
    assert max_error < 0.01, f"grad_bias error too large vs PyTorch: {max_error}"
    cocotb.log.info("grad_bias matches PyTorch")

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 2 PASSED: All gradients match PyTorch!")
    cocotb.log.info("=" * 60)


@cocotb.test()
async def test_multiple_backward_passes(dut):
    """Test 3: Multiple consecutive backward passes."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DBackwardTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 3: Multiple Backward Passes")
    cocotb.log.info("=" * 60)

    # Simple kernels
    kernels = [
        [[1.0, 0.5, 0.25], [0.5, 0.25, 0.0]],
        [[0.25, 1.0, 0.5], [0.0, 0.5, 0.25]],
        [[0.5, 0.25, 1.0], [0.25, 0.0, 0.5]],
        [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]],
        [[0.25, 0.5, 0.0], [0.0, 1.0, 0.5]],
    ]

    await tb.load_kernels(kernels)

    for iteration in range(3):
        cocotb.log.info(f"\n--- Iteration {iteration + 1} ---")

        # Different window data each iteration
        window_data = [
            [1.0 + iteration * 0.1, 0.5 - iteration * 0.1],
            [2.0 - iteration * 0.2, 0.0 + iteration * 0.1],
            [0.0 + iteration * 0.1, 1.0 - iteration * 0.1],
        ]

        grad_output = [0.5 + iteration * 0.1] * 5

        await tb.send_window_data(window_data)
        hw_grad_input, hw_grad_weight, hw_grad_bias = await tb.run_backward_pass(grad_output)
        golden_grad_input, golden_grad_weight, golden_grad_bias = tb.compute_golden_backward(
            grad_output, window_data, kernels)

        max_error = max(abs(hw - golden) for hw, golden in zip(hw_grad_input, golden_grad_input))
        cocotb.log.info(f"Max grad_input error: {max_error:.6f}")
        assert max_error < 0.1, f"Iteration {iteration}: grad_input error too large"

        # Wait for ready before next iteration
        timeout = 0
        while dut.backward_ready.value == 0:
            await RisingEdge(dut.clk)
            timeout += 1
            if timeout > 100:
                break

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 3 PASSED: Multiple backward passes work")
    cocotb.log.info("=" * 60)
