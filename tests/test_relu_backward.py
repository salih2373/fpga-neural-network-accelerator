import cocotb
from cocotb.triggers import RisingEdge, Timer
from cocotb.clock import Clock
import torch
import torch.nn as nn

# ============================================================================
# CONFIGURATION
# ============================================================================
NUM_CHANNELS = 4
DATA_WIDTH = 8
FRAC_BITS = 4  # Q4.4 fixed-point format

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def float_to_fixed(value, frac_bits, width):
    """Convert floating point to fixed-point representation"""
    scaled = int(value * (2 ** frac_bits))

    # Handle negative numbers (two's complement)
    if scaled < 0:
        scaled = (1 << width) + scaled

    return scaled & ((1 << width) - 1)


def fixed_to_float(value, frac_bits, width):
    """Convert fixed-point to floating point"""
    # Check if negative (MSB set)
    if value & (1 << (width - 1)):
        value = value - (1 << width)

    return value / (2 ** frac_bits)


def create_vector(values, data_width):
    """Concatenate multiple values into one vector"""
    result = 0
    for i, val in enumerate(values):
        result |= (val << (i * data_width))
    return result


def extract_vector(vector, num_channels, data_width):
    """Extract individual values from concatenated vector"""
    outputs = []
    mask = (1 << data_width) - 1

    for i in range(num_channels):
        val = (vector >> (i * data_width)) & mask
        outputs.append(val)

    return outputs


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.valid_in.value = 0
    dut.grad_output_valid.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    cocotb.log.info("Reset complete")


async def forward_pass(dut, inputs_float):
    """Perform forward pass through ReLU"""
    # Convert to fixed-point
    inputs_fixed = [float_to_fixed(val, FRAC_BITS, DATA_WIDTH) for val in inputs_float]
    data_vector = create_vector(inputs_fixed, DATA_WIDTH)

    # Send to DUT
    dut.data_in.value = data_vector
    dut.valid_in.value = 1
    await RisingEdge(dut.clk)
    dut.valid_in.value = 0

    # Read outputs (combinational, available immediately)
    output_vector = int(dut.data_out.value)
    outputs_fixed = extract_vector(output_vector, NUM_CHANNELS, DATA_WIDTH)
    outputs_float = [fixed_to_float(val, FRAC_BITS, DATA_WIDTH) for val in outputs_fixed]

    cocotb.log.info(f"Forward - Input:  {inputs_float}")
    cocotb.log.info(f"Forward - Output: {outputs_float}")

    return outputs_float


async def backward_pass(dut, grad_outputs_float):
    """Perform backward pass through ReLU"""
    # Convert to fixed-point
    grad_outputs_fixed = [float_to_fixed(val, FRAC_BITS, DATA_WIDTH) for val in grad_outputs_float]
    grad_vector = create_vector(grad_outputs_fixed, DATA_WIDTH)

    # Send to DUT
    dut.grad_output_data.value = grad_vector
    dut.grad_output_valid.value = 1
    await RisingEdge(dut.clk)
    dut.grad_output_valid.value = 0

    # Read gradient inputs (combinational, available immediately)
    grad_input_vector = int(dut.grad_input_data.value)
    grad_inputs_fixed = extract_vector(grad_input_vector, NUM_CHANNELS, DATA_WIDTH)
    grad_inputs_float = [fixed_to_float(val, FRAC_BITS, DATA_WIDTH) for val in grad_inputs_fixed]

    cocotb.log.info(f"Backward - Grad Output: {grad_outputs_float}")
    cocotb.log.info(f"Backward - Grad Input:  {grad_inputs_float}")

    return grad_inputs_float


# ============================================================================
# TEST CASES
# ============================================================================

@cocotb.test()
async def test_backward_all_positive(dut):
    """Test 1: All positive activations - gradients should pass through"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 1: Backward Pass - All Positive Activations")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Forward pass with all positive inputs
    inputs = [1.0, 2.5, 0.5, 3.75]
    outputs = await forward_pass(dut, inputs)

    # Backward pass - all gradients should pass through since all activations were positive
    grad_outputs = [0.5, 1.0, 0.25, 2.0]
    grad_inputs = await backward_pass(dut, grad_outputs)

    # Expected: gradients pass through unchanged
    expected = [0.5, 1.0, 0.25, 2.0]

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(grad_inputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={grad_inputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} gradient mismatch!"

    cocotb.log.info("✓ TEST 1 PASSED!")


@cocotb.test()
async def test_backward_all_negative(dut):
    """Test 2: All negative activations - gradients should be zeroed"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 2: Backward Pass - All Negative Activations")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Forward pass with all negative inputs
    inputs = [-1.0, -2.5, -0.5, -3.75]
    outputs = await forward_pass(dut, inputs)

    # Backward pass - all gradients should be zero since all activations were negative
    grad_outputs = [0.5, 1.0, 0.25, 2.0]
    grad_inputs = await backward_pass(dut, grad_outputs)

    # Expected: all gradients zeroed
    expected = [0.0, 0.0, 0.0, 0.0]

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(grad_inputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={grad_inputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} gradient mismatch!"

    cocotb.log.info("✓ TEST 2 PASSED!")


@cocotb.test()
async def test_backward_mixed(dut):
    """Test 3: Mixed activations - gradients pass through only for positive"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 3: Backward Pass - Mixed Activations")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Forward pass with mixed inputs
    inputs = [2.0, -1.5, 0.75, -0.25]
    outputs = await forward_pass(dut, inputs)

    # Backward pass
    grad_outputs = [0.5, 1.0, 0.25, 2.0]
    grad_inputs = await backward_pass(dut, grad_outputs)

    # Expected: gradients pass through only for positive activations
    # inputs[0]=2.0 (positive) → grad passes
    # inputs[1]=-1.5 (negative) → grad zeroed
    # inputs[2]=0.75 (positive) → grad passes
    # inputs[3]=-0.25 (negative) → grad zeroed
    expected = [0.5, 0.0, 0.25, 0.0]

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(grad_inputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={grad_inputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} gradient mismatch!"

    cocotb.log.info("✓ TEST 3 PASSED!")


@cocotb.test()
async def test_backward_pytorch_validation(dut):
    """Test 4: Validate against PyTorch ReLU backward pass"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 4: PyTorch Validation")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # Test with random-ish values
    inputs_float = [1.5, -0.75, 2.25, -1.25]

    # PyTorch forward pass
    inputs_torch = torch.tensor(inputs_float, requires_grad=True)
    relu = nn.ReLU()
    outputs_torch = relu(inputs_torch)

    cocotb.log.info(f"PyTorch Forward Input:  {inputs_torch.tolist()}")
    cocotb.log.info(f"PyTorch Forward Output: {outputs_torch.tolist()}")

    # VHDL forward pass
    outputs_vhdl = await forward_pass(dut, inputs_float)

    # Verify forward pass matches PyTorch
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(outputs_vhdl[i] - outputs_torch[i].item())
        cocotb.log.info(f"Forward Channel[{i}]: PyTorch={outputs_torch[i].item():.3f}, VHDL={outputs_vhdl[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Forward pass channel {i} mismatch!"

    # PyTorch backward pass
    grad_outputs_float = [0.5, 1.0, 0.75, 0.25]
    grad_outputs_torch = torch.tensor(grad_outputs_float)
    outputs_torch.backward(grad_outputs_torch)
    grad_inputs_torch = inputs_torch.grad

    cocotb.log.info(f"PyTorch Backward Grad Output: {grad_outputs_torch.tolist()}")
    cocotb.log.info(f"PyTorch Backward Grad Input:  {grad_inputs_torch.tolist()}")

    # VHDL backward pass
    grad_inputs_vhdl = await backward_pass(dut, grad_outputs_float)

    # Verify backward pass matches PyTorch
    for i in range(NUM_CHANNELS):
        error = abs(grad_inputs_vhdl[i] - grad_inputs_torch[i].item())
        cocotb.log.info(f"Backward Channel[{i}]: PyTorch={grad_inputs_torch[i].item():.3f}, VHDL={grad_inputs_vhdl[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Backward pass channel {i} mismatch!"

    cocotb.log.info("✓ TEST 4 PASSED - PyTorch validation successful!")


@cocotb.test()
async def test_multiple_iterations(dut):
    """Test 5: Multiple forward-backward iterations"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 5: Multiple Forward-Backward Iterations")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    test_cases = [
        ([1.0, -1.0, 2.0, -2.0], [0.5, 0.5, 0.5, 0.5], [0.5, 0.0, 0.5, 0.0]),
        ([0.5, 0.25, -0.5, -0.25], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]),
        ([-3.0, 3.0, -1.0, 1.0], [0.25, 0.25, 0.25, 0.25], [0.0, 0.25, 0.0, 0.25]),
    ]

    tolerance = 0.1

    for iteration, (inputs, grad_outputs, expected_grad_inputs) in enumerate(test_cases):
        cocotb.log.info(f"\n--- Iteration {iteration + 1} ---")

        # Forward pass
        outputs = await forward_pass(dut, inputs)

        # Backward pass
        grad_inputs = await backward_pass(dut, grad_outputs)

        # Verify
        for i in range(NUM_CHANNELS):
            error = abs(grad_inputs[i] - expected_grad_inputs[i])
            cocotb.log.info(f"Channel[{i}]: Expected={expected_grad_inputs[i]:.3f}, Got={grad_inputs[i]:.3f}, Error={error:.3f}")
            assert error < tolerance, f"Iteration {iteration + 1}, Channel {i} mismatch!"

        cocotb.log.info(f"✓ Iteration {iteration + 1} passed")

    cocotb.log.info("\n✓ TEST 5 PASSED - All iterations successful!")
