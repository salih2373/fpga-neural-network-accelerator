"""
CocoTB test for conv1d_multichannel_mux_v1_trainable backward pass.

Tests the VHDL implementation of conv1d backward pass against PyTorch autograd.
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


class Conv1DTrainableTestbench:
    """Testbench for conv1d trainable component."""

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
        self.dut.valid_in.value = 0
        self.dut.kernel_we.value = 0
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

    async def send_window(self, window_data):
        """Send window samples and get forward pass output."""
        for i in range(self.KERNEL_SIZE):
            while self.dut.ready_out.value == 0:
                await RisingEdge(self.dut.clk)

            concat_input = 0
            for ch in range(self.INPUT_CHANNELS):
                fixed_val = self.to_fixed(window_data[i][ch])
                concat_input |= (fixed_val << (ch * self.INPUT_WIDTH))

            self.dut.data_in.value = concat_input
            self.dut.valid_in.value = 1
            await RisingEdge(self.dut.clk)
            self.dut.valid_in.value = 0

        # Wait for valid_out
        timeout = 0
        while self.dut.valid_out.value == 0:
            await RisingEdge(self.dut.clk)
            timeout += 1
            if timeout > 500:
                raise Exception("Timeout waiting for forward pass valid_out")

        # Read forward output
        conv_out = int(self.dut.conv_out.value)
        outputs = []
        for ch in range(self.OUTPUT_CHANNELS):
            ch_raw = (conv_out >> (ch * self.OUTPUT_WIDTH)) & ((1 << self.OUTPUT_WIDTH) - 1)
            outputs.append(self.from_fixed(ch_raw))

        return outputs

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
async def test_forward_pass_still_works(dut):
    """Test 1: Verify forward pass still works correctly."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DTrainableTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 1: Forward Pass Verification")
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

    await tb.load_kernels(kernels)
    hw_output = await tb.send_window(window_data)

    # Expected: [1.0, 2.0, 0.0, 1.5, 0.5]
    expected = [1.0, 2.0, 0.0, 1.5, 0.5]

    cocotb.log.info(f"Hardware output: {hw_output}")
    cocotb.log.info(f"Expected output: {expected}")

    max_error = 0
    for i, (hw, exp) in enumerate(zip(hw_output, expected)):
        error = abs(hw - exp)
        max_error = max(max_error, error)
        cocotb.log.info(f"  Ch {i}: HW={hw:.4f}, Expected={exp:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"Forward pass error too large: {max_error}"
    cocotb.log.info("✅ Test 1 PASSED: Forward pass works correctly")


@cocotb.test()
async def test_backward_pass_simple(dut):
    """Test 2: Simple backward pass test."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DTrainableTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 2: Simple Backward Pass")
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

    await tb.load_kernels(kernels)

    # Run forward pass
    hw_output = await tb.send_window(window_data)
    cocotb.log.info(f"Forward output: {hw_output}")

    # Simple grad_output: all 1.0
    grad_output = [1.0, 1.0, 1.0, 1.0, 1.0]

    # Run backward pass
    hw_grad_input, hw_grad_weight, hw_grad_bias = await tb.run_backward_pass(grad_output)

    # Compute golden
    golden_grad_input, golden_grad_weight, golden_grad_bias = tb.compute_golden_backward(
        grad_output, window_data, kernels)

    cocotb.log.info("\n--- grad_input comparison ---")
    max_error = 0
    for i, (hw, golden) in enumerate(zip(hw_grad_input, golden_grad_input)):
        error = abs(hw - golden)
        max_error = max(max_error, error)
        in_ch = i // tb.KERNEL_SIZE
        k = i % tb.KERNEL_SIZE
        cocotb.log.info(f"  [{in_ch}][{k}]: HW={hw:.4f}, Golden={golden:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"grad_input error too large: {max_error}"
    cocotb.log.info(f"Max grad_input error: {max_error:.6f} ✅")

    cocotb.log.info("\n--- grad_bias comparison ---")
    max_error = 0
    for i, (hw, golden) in enumerate(zip(hw_grad_bias, golden_grad_bias)):
        error = abs(hw - golden)
        max_error = max(max_error, error)
        cocotb.log.info(f"  [{i}]: HW={hw:.4f}, Golden={golden:.4f}, Error={error:.4f}")

    assert max_error < 0.1, f"grad_bias error too large: {max_error}"
    cocotb.log.info(f"Max grad_bias error: {max_error:.6f} ✅")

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
    cocotb.log.info(f"Max grad_weight error: {max_error:.6f} ✅")

    cocotb.log.info("=" * 60)
    cocotb.log.info("✅ Test 2 PASSED: Simple backward pass works")
    cocotb.log.info("=" * 60)


@cocotb.test()
async def test_backward_pass_pytorch_validation(dut):
    """Test 3: Validate backward pass against PyTorch."""
    if not PYTORCH_AVAILABLE:
        cocotb.log.warning("PyTorch not available - skipping test")
        return

    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())

    tb = Conv1DTrainableTestbench(dut)
    await tb.reset()

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test 3: PyTorch Validation")
    cocotb.log.info("=" * 60)

    # Random but reproducible kernels
    np.random.seed(42)
    kernels = np.random.uniform(-1.0, 1.0, (tb.OUTPUT_CHANNELS, tb.INPUT_CHANNELS, tb.KERNEL_SIZE))
    # Quantize to fixed-point precision
    kernels = np.round(kernels * 16) / 16
    kernels = kernels.tolist()

    window_data = [
        [0.75, -0.5],
        [1.0, 0.25],
        [-0.25, 0.5],
    ]

    await tb.load_kernels(kernels)

    # Run forward pass
    hw_output = await tb.send_window(window_data)
    cocotb.log.info(f"Forward output: {hw_output}")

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

    # Reorder hw_grad_input to match PyTorch layout
    # Our layout: [in_ch * KERNEL_SIZE + k] where we iterate in_ch first, then k
    # PyTorch layout: same but transposed window

    cocotb.log.info("\n--- grad_input comparison with PyTorch ---")
    max_error = 0
    for i in range(len(hw_grad_input)):
        in_ch = i // tb.KERNEL_SIZE
        k = i % tb.KERNEL_SIZE
        # Map to PyTorch layout
        pytorch_idx = k * tb.INPUT_CHANNELS + in_ch
        hw = hw_grad_input[i]
        pytorch = pytorch_grad_input[pytorch_idx] if pytorch_idx < len(pytorch_grad_input) else 0
        error = abs(hw - pytorch)
        max_error = max(max_error, error)
        cocotb.log.info(f"  [{in_ch}][{k}]: HW={hw:.4f}, PyTorch={pytorch:.4f}, Error={error:.4f}")

    cocotb.log.info(f"Max grad_input error: {max_error:.6f}")
    assert max_error < 0.2, f"grad_input error too large vs PyTorch: {max_error}"
    cocotb.log.info("✅ grad_input matches PyTorch")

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
    cocotb.log.info("✅ grad_weight matches PyTorch")

    cocotb.log.info("\n--- grad_bias comparison with PyTorch ---")
    max_error = 0
    for i in range(tb.OUTPUT_CHANNELS):
        hw = hw_grad_bias[i]
        pytorch = pytorch_grad_bias[i]
        error = abs(hw - pytorch)
        max_error = max(max_error, error)

    cocotb.log.info(f"Max grad_bias error: {max_error:.6f}")
    assert max_error < 0.01, f"grad_bias error too large vs PyTorch: {max_error}"
    cocotb.log.info("✅ grad_bias matches PyTorch")

    cocotb.log.info("=" * 60)
    cocotb.log.info("✅ Test 3 PASSED: All gradients match PyTorch!")
    cocotb.log.info("=" * 60)
