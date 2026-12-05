import cocotb
from cocotb.triggers import RisingEdge, Timer
from cocotb.clock import Clock

# ============================================================================
# CONFIGURATION
# ============================================================================
INPUT_SIZE = 3      # 3 input neurons
OUTPUT_SIZE = 2     # 2 output neurons
INPUT_WIDTH = 8     # 8-bit inputs
WEIGHT_WIDTH = 8    # 8-bit weights
OUTPUT_WIDTH = 16   # 16-bit outputs
FRAC_BITS = 4       # Q4.4 fixed-point format

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def float_to_fixed(value, frac_bits, width):
    """Convert floating point to fixed-point representation"""
    # Scale by 2^frac_bits
    scaled = int(value * (2 ** frac_bits))

    # Handle negative numbers (two's complement)
    if scaled < 0:
        scaled = (1 << width) + scaled

    # Mask to width bits
    return scaled & ((1 << width) - 1)


def fixed_to_float(value, frac_bits, width):
    """Convert fixed-point to floating point"""
    # Check if negative (MSB set)
    if value & (1 << (width - 1)):
        # Two's complement
        value = value - (1 << width)

    return value / (2 ** frac_bits)


def create_input_vector(inputs, input_width):
    """
    Concatenate multiple inputs into one vector
    inputs: list of integer values [input0, input1, input2, ...]
    Returns: single integer representing concatenated vector
    """
    result = 0
    for i, val in enumerate(inputs):
        result |= (val << (i * input_width))
    return result


def extract_output_vector(output_vector, num_outputs, output_width):
    """
    Extract individual outputs from concatenated output vector
    Returns: list of integers [output0, output1, ...]
    """
    outputs = []
    mask = (1 << output_width) - 1

    for i in range(num_outputs):
        output_val = (output_vector >> (i * output_width)) & mask
        outputs.append(output_val)

    return outputs


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.input_valid.value = 0
    dut.weight_we.value = 0
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    cocotb.log.info("Reset complete")


async def load_weight(dut, input_idx, output_idx, weight_value):
    """
    Load a single weight into the layer
    weight[input_idx, output_idx] = weight_value
    """
    dut.weight_we.value = 1
    dut.weight_in_addr.value = input_idx
    dut.weight_out_addr.value = output_idx
    dut.weight_data.value = weight_value
    await RisingEdge(dut.clk)
    dut.weight_we.value = 0
    cocotb.log.info(f"Loaded weight[{input_idx},{output_idx}] = {weight_value}")


async def load_all_weights(dut, weight_matrix_float):
    """
    Load entire weight matrix
    weight_matrix_float: 2D list/array [input_size][output_size]
    """
    cocotb.log.info("Loading weights...")

    for in_idx in range(INPUT_SIZE):
        for out_idx in range(OUTPUT_SIZE):
            weight_float = weight_matrix_float[in_idx][out_idx]
            weight_fixed = float_to_fixed(weight_float, FRAC_BITS, WEIGHT_WIDTH)
            await load_weight(dut, in_idx, out_idx, weight_fixed)

    cocotb.log.info("All weights loaded!")


async def send_input(dut, input_values_float):
    """
    Send input vector to the layer
    input_values_float: list of float values [input0, input1, input2]
    """
    # Convert to fixed-point
    input_fixed = [float_to_fixed(val, FRAC_BITS, INPUT_WIDTH)
                   for val in input_values_float]

    # Create concatenated vector
    input_vector = create_input_vector(input_fixed, INPUT_WIDTH)

    # Send to DUT
    dut.input_vector.value = input_vector
    dut.input_valid.value = 1
    await RisingEdge(dut.clk)
    dut.input_valid.value = 0

    cocotb.log.info(f"Sent input: {input_values_float}")
    cocotb.log.info(f"  Fixed-point: {[hex(x) for x in input_fixed]}")


async def wait_for_output(dut, timeout_cycles=50):
    """Wait for output_valid to go high"""
    for _ in range(timeout_cycles):
        await RisingEdge(dut.clk)
        if dut.output_valid.value == 1:
            cocotb.log.info("Output ready!")
            return True

    cocotb.log.error(f"Timeout waiting for output_valid!")
    return False


def get_outputs(dut):
    """Read and parse output vector"""
    output_vector = int(dut.output_vector.value)
    outputs_fixed = extract_output_vector(output_vector, OUTPUT_SIZE, OUTPUT_WIDTH)
    outputs_float = [fixed_to_float(val, FRAC_BITS, OUTPUT_WIDTH)
                     for val in outputs_fixed]

    cocotb.log.info(f"Output (float): {outputs_float}")
    cocotb.log.info(f"Output (fixed): {[hex(x) for x in outputs_fixed]}")

    return outputs_float


# ============================================================================
# TEST CASES
# ============================================================================

@cocotb.test()
async def test_identity_weights(dut):
    """
    Test 1: Identity-like weights (easy verification)

    Weights:       Out0  Out1
    Input0:        1.0   0.0
    Input1:        0.0   1.0
    Input2:        0.0   0.0

    Input: [2.0, 3.0, 1.0]
    Expected Output: [2.0, 3.0]
    """
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 1: Identity-like Weights")
    cocotb.log.info("=" * 60)

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Define weights (identity-like)
    weights = [
        [1.0, 0.0],  # Input 0 → Output 0
        [0.0, 1.0],  # Input 1 → Output 1
        [0.0, 0.0]  # Input 2 → unused
    ]

    # Load weights
    await load_all_weights(dut, weights)
    await RisingEdge(dut.clk)

    # Define input
    inputs = [2.0, 3.0, 1.0]

    # Expected output (manual calculation)
    # output[0] = 2.0*1.0 + 3.0*0.0 + 1.0*0.0 = 2.0
    # output[1] = 2.0*0.0 + 3.0*1.0 + 1.0*0.0 = 3.0
    expected = [2.0, 3.0]

    # Send input
    await send_input(dut, inputs)

    # Wait for output
    success = await wait_for_output(dut)
    assert success, "Timeout waiting for output!"

    # Get outputs
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.2  # Allow some error due to quantization
    for i in range(OUTPUT_SIZE):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Output[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Output {i} mismatch! Expected {expected[i]}, got {outputs[i]}"

    cocotb.log.info("✓ TEST 1 PASSED!")


@cocotb.test()
async def test_simple_weights(dut):
    """
    Test 2: Simple known weights

    Weights:       Out0  Out1
    Input0:        0.5   1.0
    Input1:        1.0   0.5
    Input2:        0.25  0.25

    Input: [2.0, 1.0, 0.0]
    Expected Output: [2.0, 2.5]
    """
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 2: Simple Weights")
    cocotb.log.info("=" * 60)

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Define weights
    weights = [
        [0.5, 1.0],
        [1.0, 0.5],
        [0.25, 0.25]
    ]

    # Load weights
    await load_all_weights(dut, weights)
    await RisingEdge(dut.clk)

    # Define input
    inputs = [2.0, 1.0, 0.0]

    # Expected output (manual calculation)
    # output[0] = 2.0*0.5 + 1.0*1.0 + 0.0*0.25 = 1.0 + 1.0 = 2.0
    # output[1] = 2.0*1.0 + 1.0*0.5 + 0.0*0.25 = 2.0 + 0.5 = 2.5
    expected = [2.0, 2.5]

    # Send input
    await send_input(dut, inputs)

    # Wait for output
    success = await wait_for_output(dut)
    assert success, "Timeout waiting for output!"

    # Get outputs
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.2
    for i in range(OUTPUT_SIZE):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Output[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Output {i} mismatch!"

    cocotb.log.info("✓ TEST 2 PASSED!")


@cocotb.test()
async def test_back_to_back_inputs(dut):
    """
    Test 4: Send multiple inputs back-to-back
    Tests that the layer can handle consecutive inferences
    """
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 4: Back-to-Back Inputs")
    cocotb.log.info("=" * 60)

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Simple weights
    weights = [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0]
    ]
    await load_all_weights(dut, weights)
    await RisingEdge(dut.clk)

    # Multiple inputs to send
    test_cases = [
        ([1.0, 2.0, 0.0], [1.0, 2.0]),
        ([3.0, 4.0, 0.0], [3.0, 4.0]),
        ([0.5, 1.5, 0.0], [0.5, 1.5])
    ]

    for inputs, expected in test_cases:
        cocotb.log.info(f"\nSending input: {inputs}")

        # Wait for ready
        timeout = 0
        while dut.ready.value != 1 and timeout < 20:
            await RisingEdge(dut.clk)
            timeout += 1

        assert dut.ready.value == 1, "Layer not ready!"

        # Send input
        await send_input(dut, inputs)

        # Wait for output
        success = await wait_for_output(dut)
        assert success, "Timeout!"

        # Verify
        outputs = get_outputs(dut)
        tolerance = 0.2
        for i in range(OUTPUT_SIZE):
            error = abs(outputs[i] - expected[i])
            assert error < tolerance, f"Output {i} mismatch!"

    cocotb.log.info("✓ TEST 4 PASSED!")


@cocotb.test()
async def test_ready_signal(dut):
    """
    Test 5: Verify ready signal behaves correctly
    """
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 5: Ready Signal Behavior")
    cocotb.log.info("=" * 60)

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Load simple weights
    weights = [[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
    await load_all_weights(dut, weights)
    await RisingEdge(dut.clk)

    # Check ready is high initially
    assert dut.ready.value == 1, "Ready should be high after reset!"
    cocotb.log.info("✓ Ready high initially")

    # Send input
    await send_input(dut, [1.0, 1.0, 0.0])

    # Ready should go low during computation
    await RisingEdge(dut.clk)
    assert dut.ready.value == 0, "Ready should be low during computation!"
    cocotb.log.info("✓ Ready low during computation")

    # Wait for output
    await wait_for_output(dut)

    # Ready should go high again
    assert dut.ready.value == 1, "Ready should be high when output ready!"
    cocotb.log.info("✓ Ready high when output ready")

    cocotb.log.info("✓ TEST 5 PASSED!")
