"""
Test file for linear_layer.vhd backward pass

Tests the backward pass implementation against PyTorch reference.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import torch
import torch.nn as nn
import numpy as np

# Configuration (must match VHDL generics)
INPUT_SIZE = 8
OUTPUT_SIZE = 4
INPUT_WIDTH = 8
WEIGHT_WIDTH = 8
OUTPUT_WIDTH = 16
FRAC_BITS = 4

# Fixed-point conversion helpers
def float_to_fixed(value, frac_bits, width):
    """Convert float to fixed-point representation"""
    max_val = (1 << (width - 1)) - 1
    min_val = -(1 << (width - 1))
    fixed = int(round(value * (1 << frac_bits)))
    return max(min_val, min(max_val, fixed))

def fixed_to_float(value, frac_bits, width):
    """Convert fixed-point to float"""
    # Handle two's complement
    if isinstance(value, int):
        if value >= (1 << (width - 1)):
            value -= (1 << width)
    else:
        # cocotb BinaryValue
        value = value.signed_integer

    return value / (1 << frac_bits)

def vector_to_list(vector, num_elements, element_width, frac_bits):
    """Extract list of floats from concatenated vector"""
    if hasattr(vector, 'integer'):
        vec_int = vector.integer
    else:
        vec_int = int(vector)

    result = []
    for i in range(num_elements):
        # Extract element
        element = (vec_int >> (i * element_width)) & ((1 << element_width) - 1)
        # Convert to float
        result.append(fixed_to_float(element, frac_bits, element_width))
    return result

def list_to_vector(values, element_width, frac_bits):
    """Convert list of floats to concatenated vector"""
    result = 0
    for i, value in enumerate(values):
        fixed = float_to_fixed(value, frac_bits, element_width)
        # Ensure positive representation for bit vector
        if fixed < 0:
            fixed = (1 << element_width) + fixed
        result |= (fixed << (i * element_width))
    return result

# Async helper functions
async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.input_valid.value = 0
    dut.weight_we.value = 0
    dut.backward_trigger.value = 0
    dut.grad_output_valid.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)

async def load_weight(dut, input_idx, output_idx, value):
    """Load a single weight into the weight matrix"""
    dut.weight_we.value = 1
    dut.weight_data.value = float_to_fixed(value, FRAC_BITS, WEIGHT_WIDTH)
    dut.weight_in_addr.value = input_idx
    dut.weight_out_addr.value = output_idx
    await RisingEdge(dut.clk)
    dut.weight_we.value = 0

async def load_all_weights(dut, weight_matrix):
    """Load complete weight matrix [OUTPUT_SIZE][INPUT_SIZE]"""
    for out_idx in range(OUTPUT_SIZE):
        for in_idx in range(INPUT_SIZE):
            await load_weight(dut, in_idx, out_idx, weight_matrix[out_idx][in_idx])

async def forward_pass(dut, input_values):
    """
    Perform forward pass
    Returns: output values as list of floats
    """
    # Convert input to vector
    input_vector = list_to_vector(input_values, INPUT_WIDTH, FRAC_BITS)
    dut.input_vector.value = input_vector
    dut.input_valid.value = 1

    await RisingEdge(dut.clk)
    dut.input_valid.value = 0

    # Wait for output_valid
    while dut.output_valid.value == 0:
        await RisingEdge(dut.clk)

    # Read output
    output = vector_to_list(dut.output_vector.value, OUTPUT_SIZE, OUTPUT_WIDTH, FRAC_BITS)

    return output

async def backward_pass(dut, grad_output_values):
    """
    Perform backward pass
    Returns: (grad_input, grad_weight_matrix, grad_bias)
    """
    # Wait until backward_ready
    timeout = 0
    while dut.backward_ready.value == 0:
        await RisingEdge(dut.clk)
        timeout += 1
        if timeout > 100:
            raise TimeoutError("Timeout waiting for backward_ready")

    # Convert grad_output to vector
    grad_output_vector = list_to_vector(grad_output_values, OUTPUT_WIDTH, FRAC_BITS)
    dut.grad_output_vector.value = grad_output_vector
    dut.grad_output_valid.value = 1
    dut.backward_trigger.value = 1

    await RisingEdge(dut.clk)
    dut.grad_output_valid.value = 0
    dut.backward_trigger.value = 0

    # Wait for grad_input_valid
    timeout = 0
    while dut.grad_input_valid.value == 0:
        await RisingEdge(dut.clk)
        timeout += 1
        if timeout > 200:
            raise TimeoutError("Timeout waiting for grad_input_valid")

    # Read grad_input
    grad_input = vector_to_list(dut.grad_input_vector.value, INPUT_SIZE, OUTPUT_WIDTH, FRAC_BITS)

    # Read grad_bias
    grad_bias = vector_to_list(dut.grad_bias_vector.value, OUTPUT_SIZE, OUTPUT_WIDTH, FRAC_BITS)

    # Collect grad_weight (streamed output)
    # Weight gradients are streamed one per cycle over OUTPUT_SIZE × INPUT_SIZE cycles
    grad_weight_matrix = [[0.0 for _ in range(INPUT_SIZE)] for _ in range(OUTPUT_SIZE)]

    # Collect all weight gradients
    collected_count = 0
    max_gradients = OUTPUT_SIZE * INPUT_SIZE
    timeout = 0

    while collected_count < max_gradients:
        await RisingEdge(dut.clk)
        timeout += 1

        if timeout > max_gradients + 50:
            raise TimeoutError(f"Timeout collecting weight gradients (got {collected_count}/{max_gradients})")

        if dut.grad_weight_valid.value == 1:
            # Read the gradient value and addresses
            out_addr = int(dut.grad_weight_out_addr.value)
            in_addr = int(dut.grad_weight_in_addr.value)
            grad_value = fixed_to_float(dut.grad_weight_data.value, FRAC_BITS, OUTPUT_WIDTH)

            grad_weight_matrix[out_addr][in_addr] = grad_value
            collected_count += 1

    return grad_input, grad_weight_matrix, grad_bias


# ============================================================================
# TESTS
# ============================================================================

@cocotb.test()
async def test_backward_pass_simple(dut):
    """Test backward pass with simple identity-like weights"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test: Backward Pass with Simple Weights")
    cocotb.log.info("=" * 60)

    # Simple weight matrix for easier validation
    # [OUTPUT_SIZE=4][INPUT_SIZE=8]
    weights = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # out0 = in0
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # out1 = in1
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # out2 = in2
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # out3 = in3
    ]

    cocotb.log.info("Loading weights...")
    await load_all_weights(dut, weights)

    # Forward pass
    input_values = [1.0, 2.0, 3.0, 4.0, 0.5, 0.25, 0.125, 0.0625]
    cocotb.log.info(f"Forward pass input: {input_values}")

    output = await forward_pass(dut, input_values)
    cocotb.log.info(f"Forward pass output: {output}")

    # Expected: [1.0, 2.0, 3.0, 4.0] (identity mapping)
    expected_output = [1.0, 2.0, 3.0, 4.0]
    for i, (exp, got) in enumerate(zip(expected_output, output)):
        error = abs(exp - got)
        cocotb.log.info(f"  Output[{i}]: expected={exp:.4f}, got={got:.4f}, error={error:.4f}")
        assert error < 0.2, f"Forward output mismatch at index {i}"

    # Backward pass
    grad_output_values = [1.0, 1.0, 1.0, 1.0]  # Simple gradient
    cocotb.log.info(f"\nBackward pass grad_output: {grad_output_values}")

    grad_input, _, grad_bias = await backward_pass(dut, grad_output_values)

    cocotb.log.info(f"Backward pass grad_input: {grad_input}")
    cocotb.log.info(f"Backward pass grad_bias: {grad_bias}")

    # Expected grad_input (for identity weights):
    # grad_input[i] = sum(grad_output[j] * W[j][i])
    # grad_input[0] = 1.0 * 1.0 = 1.0
    # grad_input[1] = 1.0 * 1.0 = 1.0
    # ...
    expected_grad_input = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    for i, (exp, got) in enumerate(zip(expected_grad_input, grad_input)):
        error = abs(exp - got)
        cocotb.log.info(f"  grad_input[{i}]: expected={exp:.4f}, got={got:.4f}, error={error:.4f}")
        assert error < 0.2, f"grad_input mismatch at index {i}"

    # Expected grad_bias (passthrough):
    expected_grad_bias = grad_output_values

    for i, (exp, got) in enumerate(zip(expected_grad_bias, grad_bias)):
        error = abs(exp - got)
        cocotb.log.info(f"  grad_bias[{i}]: expected={exp:.4f}, got={got:.4f}, error={error:.4f}")
        assert error < 0.2, f"grad_bias mismatch at index {i}"

    cocotb.log.info("✅ Test passed!")


@cocotb.test()
async def test_backward_pass_pytorch_validation(dut):
    """Validate backward pass against PyTorch autograd"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test: Backward Pass vs PyTorch")
    cocotb.log.info("=" * 60)

    # Create PyTorch linear layer
    torch.manual_seed(42)
    linear_torch = nn.Linear(INPUT_SIZE, OUTPUT_SIZE, bias=False)

    # Extract weights and quantize
    weights_torch = linear_torch.weight.detach().numpy()
    weights_quantized = [[float_to_fixed(w, FRAC_BITS, WEIGHT_WIDTH) for w in row] for row in weights_torch]
    weights_float = [[fixed_to_float(w, FRAC_BITS, WEIGHT_WIDTH) for w in row] for row in weights_quantized]

    cocotb.log.info("Loading quantized weights...")
    await load_all_weights(dut, weights_float)

    # Update PyTorch weights to match quantized values
    linear_torch.weight.data = torch.tensor(weights_float, dtype=torch.float32)

    # Forward pass - VHDL
    input_values = [1.0, -0.5, 2.0, -1.5, 0.75, -0.25, 1.25, -0.75]
    input_values_quantized = [float_to_fixed(v, FRAC_BITS, INPUT_WIDTH) for v in input_values]
    input_values_float = [fixed_to_float(v, FRAC_BITS, INPUT_WIDTH) for v in input_values_quantized]

    cocotb.log.info(f"Forward pass input: {input_values_float}")
    output_vhdl = await forward_pass(dut, input_values_float)
    cocotb.log.info(f"VHDL forward output: {output_vhdl}")

    # Forward pass - PyTorch
    x_torch = torch.tensor(input_values_float, dtype=torch.float32, requires_grad=True)
    y_torch = linear_torch(x_torch)
    cocotb.log.info(f"PyTorch forward output: {y_torch.detach().numpy().tolist()}")

    # Create grad_output
    grad_output_values = [1.0, -1.0, 0.5, -0.5]
    grad_output_quantized = [float_to_fixed(v, FRAC_BITS, OUTPUT_WIDTH) for v in grad_output_values]
    grad_output_float = [fixed_to_float(v, FRAC_BITS, OUTPUT_WIDTH) for v in grad_output_quantized]

    # Backward pass - PyTorch
    grad_output_torch = torch.tensor(grad_output_float, dtype=torch.float32)
    y_torch.backward(grad_output_torch)

    pytorch_grad_input = x_torch.grad.detach().numpy().tolist()
    pytorch_grad_weight = linear_torch.weight.grad.detach().numpy().tolist()
    cocotb.log.info(f"PyTorch grad_input: {pytorch_grad_input}")
    cocotb.log.info(f"PyTorch grad_weight shape: {len(pytorch_grad_weight)}x{len(pytorch_grad_weight[0])}")

    # Backward pass - VHDL
    grad_input_vhdl, grad_weight_vhdl, grad_bias_vhdl = await backward_pass(dut, grad_output_float)
    cocotb.log.info(f"VHDL grad_input: {grad_input_vhdl}")
    cocotb.log.info(f"VHDL grad_weight shape: {len(grad_weight_vhdl)}x{len(grad_weight_vhdl[0])}")

    # Compare grad_input
    cocotb.log.info("\nComparing grad_input:")
    max_error = 0
    for i, (pytorch_val, vhdl_val) in enumerate(zip(pytorch_grad_input, grad_input_vhdl)):
        error = abs(pytorch_val - vhdl_val)
        max_error = max(max_error, error)
        cocotb.log.info(f"  grad_input[{i}]: PyTorch={pytorch_val:.4f}, VHDL={vhdl_val:.4f}, error={error:.4f}")

    # Allow some error due to fixed-point quantization
    tolerance = 0.5  # ~3 LSBs for FRAC_BITS=4
    cocotb.log.info(f"\nMax error: {max_error:.4f}, Tolerance: {tolerance:.4f}")
    assert max_error < tolerance, f"grad_input error {max_error} exceeds tolerance {tolerance}"

    # Compare grad_bias
    cocotb.log.info("\nComparing grad_bias:")
    for i, (expected, got) in enumerate(zip(grad_output_float, grad_bias_vhdl)):
        error = abs(expected - got)
        cocotb.log.info(f"  grad_bias[{i}]: expected={expected:.4f}, got={got:.4f}, error={error:.4f}")
        assert error < 0.2, f"grad_bias mismatch at index {i}"

    # Compare grad_weight
    cocotb.log.info("\nComparing grad_weight:")
    max_weight_error = 0
    for out_idx in range(OUTPUT_SIZE):
        for in_idx in range(INPUT_SIZE):
            pytorch_val = pytorch_grad_weight[out_idx][in_idx]
            vhdl_val = grad_weight_vhdl[out_idx][in_idx]
            error = abs(pytorch_val - vhdl_val)
            max_weight_error = max(max_weight_error, error)
            if error > 0.1:  # Only log significant errors
                cocotb.log.info(f"  grad_weight[{out_idx}][{in_idx}]: PyTorch={pytorch_val:.4f}, VHDL={vhdl_val:.4f}, error={error:.4f}")

    cocotb.log.info(f"\nMax weight gradient error: {max_weight_error:.4f}, Tolerance: {tolerance:.4f}")
    assert max_weight_error < tolerance, f"grad_weight error {max_weight_error} exceeds tolerance {tolerance}"

    cocotb.log.info("✅ Test passed - all gradients match PyTorch within tolerance!")


@cocotb.test()
async def test_forward_backward_chain(dut):
    """Test chaining forward and backward passes multiple times"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    cocotb.log.info("=" * 60)
    cocotb.log.info("Test: Multiple Forward-Backward Chains")
    cocotb.log.info("=" * 60)

    # Load simple weights
    weights = [[0.5 if i == j else 0.0 for i in range(INPUT_SIZE)] for j in range(OUTPUT_SIZE)]
    await load_all_weights(dut, weights)

    # Run multiple iterations
    for iteration in range(3):
        cocotb.log.info(f"\n--- Iteration {iteration} ---")

        # Forward pass
        input_values = [(i + iteration) * 0.5 for i in range(INPUT_SIZE)]
        output = await forward_pass(dut, input_values)
        cocotb.log.info(f"Forward output: {output}")

        # Backward pass
        grad_output = [1.0] * OUTPUT_SIZE
        grad_input, _, grad_bias = await backward_pass(dut, grad_output)
        cocotb.log.info(f"Backward grad_input: {grad_input}")
        cocotb.log.info(f"Backward grad_bias: {grad_bias}")

        # Basic sanity checks
        assert len(grad_input) == INPUT_SIZE
        assert len(grad_bias) == OUTPUT_SIZE

    cocotb.log.info("✅ Multiple iterations completed successfully!")
