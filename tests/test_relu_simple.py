import cocotb
from cocotb.triggers import RisingEdge, Timer
from cocotb.clock import Clock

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
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    cocotb.log.info("Reset complete")


async def send_data(dut, values_float):
    """Send data vector to ReLU"""
    # Convert to fixed-point
    values_fixed = [float_to_fixed(val, FRAC_BITS, DATA_WIDTH) for val in values_float]

    # Create concatenated vector
    data_vector = create_vector(values_fixed, DATA_WIDTH)

    # Send to DUT
    dut.data_in.value = data_vector
    dut.valid_in.value = 1
    await RisingEdge(dut.clk)

    cocotb.log.info(f"Input (float):  {values_float}")
    cocotb.log.info(f"Input (fixed):  {[hex(x) for x in values_fixed]}")


def get_outputs(dut):
    """Read and parse output vector"""
    output_vector = int(dut.data_out.value)
    outputs_fixed = extract_vector(output_vector, NUM_CHANNELS, DATA_WIDTH)
    outputs_float = [fixed_to_float(val, FRAC_BITS, DATA_WIDTH) for val in outputs_fixed]

    cocotb.log.info(f"Output (float): {outputs_float}")
    cocotb.log.info(f"Output (fixed): {[hex(x) for x in outputs_fixed]}")

    return outputs_float


# ============================================================================
# TEST CASES
# ============================================================================

@cocotb.test()
async def test_all_positive(dut):
    """Test 1: All positive inputs should pass through unchanged"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 1: All Positive Inputs")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # All positive values
    inputs = [1.0, 2.5, 0.5, 3.75]
    expected = [1.0, 2.5, 0.5, 3.75]  # Should pass through

    await send_data(dut, inputs)

    # ReLU is combinational, output ready same cycle
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} mismatch!"

    cocotb.log.info("✓ TEST 1 PASSED!")


@cocotb.test()
async def test_all_negative(dut):
    """Test 2: All negative inputs should become zeros"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 2: All Negative Inputs")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # All negative values
    inputs = [-1.0, -2.5, -0.5, -3.75]
    expected = [0.0, 0.0, 0.0, 0.0]  # All should be zeroed

    await send_data(dut, inputs)
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} mismatch!"

    cocotb.log.info("✓ TEST 2 PASSED!")


@cocotb.test()
async def test_mixed(dut):
    """Test 3: Mixed positive/negative inputs"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 3: Mixed Positive/Negative Inputs")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # Mixed values
    inputs = [2.0, -1.5, 0.75, -0.25]
    expected = [2.0, 0.0, 0.75, 0.0]  # Negative → 0, positive → pass

    await send_data(dut, inputs)
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} mismatch!"

    cocotb.log.info("✓ TEST 3 PASSED!")


@cocotb.test()
async def test_zero_input(dut):
    """Test 4: Zero inputs should remain zero"""
    cocotb.log.info("=" * 60)
    cocotb.log.info("TEST 4: Zero Inputs")
    cocotb.log.info("=" * 60)

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)

    # All zeros
    inputs = [0.0, 0.0, 0.0, 0.0]
    expected = [0.0, 0.0, 0.0, 0.0]

    await send_data(dut, inputs)
    outputs = get_outputs(dut)

    # Verify
    tolerance = 0.1
    for i in range(NUM_CHANNELS):
        error = abs(outputs[i] - expected[i])
        cocotb.log.info(f"Channel[{i}]: Expected={expected[i]:.3f}, Got={outputs[i]:.3f}, Error={error:.3f}")
        assert error < tolerance, f"Channel {i} mismatch!"

    cocotb.log.info("✓ TEST 4 PASSED!")
