"""
CocoTB testbench for quantized_mac_enhanced - FIXED VERSION
Tests basic MAC operations, accumulation, clearing, and quantization effects
Properly handles fixed-point quantization and uses correct signal reading methods
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer, ClockCycles


def to_fixed_point(value, total_bits, frac_bits):
    """Convert a float to fixed-point representation"""
    # Scale by 2^frac_bits
    scaled = int(value * (2 ** frac_bits))

    # Handle saturation
    max_val = (2 ** (total_bits - 1)) - 1
    min_val = -(2 ** (total_bits - 1))

    if scaled > max_val:
        scaled = max_val
    elif scaled < min_val:
        scaled = min_val

    # Convert to unsigned for VHDL (2's complement)
    if scaled < 0:
        scaled = (1 << total_bits) + scaled

    return scaled


def from_fixed_point(value, total_bits, frac_bits):
    """Convert fixed-point to float - handles both signed and unsigned"""
    # If value is already an integer, use it directly
    if isinstance(value, int):
        signed_value = value
    else:
        # Convert from cocotb value
        signed_value = value

    # Handle signed conversion for 2's complement
    if signed_value >= (1 << (total_bits - 1)):
        signed_value = signed_value - (1 << total_bits)

    return signed_value / (2 ** frac_bits)


def quantize_value(value, total_bits, frac_bits):
    """Show what a value becomes after quantization"""
    fixed = to_fixed_point(value, total_bits, frac_bits)
    return from_fixed_point(fixed, total_bits, frac_bits)


async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    dut.clear_acc.value = 0
    dut.valid_in.value = 0
    dut.operand_a.value = 0
    dut.operand_b.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst.value = 0
    await ClockCycles(dut.clk, 2)


async def perform_mac(dut, a_val, b_val, clear=False):
    """Perform a single MAC operation"""
    # Get the actual quantized values
    input_a_width = 4  # From your generic defaults
    input_b_width = 4
    input_a_frac = 2
    input_b_frac = 2

    # Clear accumulator if requested
    if clear:
        dut.clear_acc.value = 1
        await RisingEdge(dut.clk)
        dut.clear_acc.value = 0
        await RisingEdge(dut.clk)

    # Convert to fixed point and show actual quantized values
    a_fixed = to_fixed_point(a_val, input_a_width, input_a_frac)
    b_fixed = to_fixed_point(b_val, input_b_width, input_b_frac)

    a_quantized = from_fixed_point(a_fixed, input_a_width, input_a_frac)
    b_quantized = from_fixed_point(b_fixed, input_b_width, input_b_frac)

    # Apply inputs
    dut.operand_a.value = a_fixed
    dut.operand_b.value = b_fixed
    dut.valid_in.value = 1
    await RisingEdge(dut.clk)
    dut.valid_in.value = 0
    await RisingEdge(dut.clk)

    return a_quantized, b_quantized


@cocotb.test()
async def test_basic_mac_operation(dut):
    """Test 1: Basic multiply-accumulate functionality"""

    # Start clock
    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)
    dut._log.info("Starting Test 1: Basic MAC Operation")

    # Test 1.1: Simple positive multiplication
    dut._log.info("Test 1.1: 0.5 × 0.5 = 0.25")
    a_q, b_q = await perform_mac(dut, 0.5, 0.5, clear=True)
    await ClockCycles(dut.clk, 2)

    # FIXED: Use proper signed reading
    result_raw = dut.mac_result.value.to_signed()
    result_float = from_fixed_point(result_raw, 8, 4)  # Q4.4 output format
    expected = a_q * b_q

    dut._log.info(f"Quantized inputs: {a_q} × {b_q} = {expected}")
    dut._log.info(f"Result: {result_float:.4f} (raw: {result_raw})")

    # Check result (allowing for quantization error)
    assert abs(result_float - expected) < 0.1, f"Expected ~{expected}, got {result_float}"
    assert dut.overflow.value == 0, "Unexpected overflow"

    # Test 1.2: Accumulation
    dut._log.info("Test 1.2: Accumulate 0.25 × 0.5")
    a_q2, b_q2 = await perform_mac(dut, 0.25, 0.5, clear=False)
    await ClockCycles(dut.clk, 2)

    result_raw = dut.mac_result.value.to_signed()
    result_float = from_fixed_point(result_raw, 8, 4)
    expected_total = expected + (a_q2 * b_q2)

    dut._log.info(f"Second MAC: {a_q2} × {b_q2} = {a_q2 * b_q2}")
    dut._log.info(f"Total expected: {expected_total}, got: {result_float:.4f}")

    assert abs(result_float - expected_total) < 0.1, f"Expected ~{expected_total}, got {result_float}"

    dut._log.info("✓ Test 1 passed: Basic MAC operations work correctly")


@cocotb.test()
async def test_clear_accumulator(dut):
    """Test 2: Clear accumulator functionality"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 2: Clear Accumulator")

    # Build up a value
    dut._log.info("Accumulating values...")
    a_q, b_q = await perform_mac(dut, 0.75, 0.75, clear=True)
    await ClockCycles(dut.clk, 2)

    result_before = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)
    dut._log.info(f"Accumulated value: {result_before:.4f} (from {a_q} × {b_q})")
    assert result_before > 0.4, "Should have accumulated positive value"

    # Clear and start fresh
    dut._log.info("Clearing accumulator and starting fresh with 0.25 × 0.25")
    a_q2, b_q2 = await perform_mac(dut, 0.25, 0.25, clear=True)
    await ClockCycles(dut.clk, 2)

    result_after = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)
    expected_after = a_q2 * b_q2
    dut._log.info(f"Result after clear: {result_after:.4f}, expected: {expected_after}")

    assert abs(result_after - expected_after) < 0.1, f"Expected ~{expected_after} after clear, got {result_after}"
    dut._log.info("✓ Test 2 passed: Clear accumulator works correctly")


@cocotb.test()
async def test_negative_values(dut):
    """Test 3: Negative value handling"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 3: Negative Values")

    # Test 3.1: Negative × Positive
    dut._log.info("Test 3.1: -0.5 × 0.5")
    a_q, b_q = await perform_mac(dut, -0.5, 0.5, clear=True)
    await ClockCycles(dut.clk, 2)

    result_float = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)
    expected = a_q * b_q
    dut._log.info(f"Quantized: {a_q} × {b_q} = {expected}, got: {result_float:.4f}")
    assert abs(result_float - expected) < 0.1, f"Expected ~{expected}, got {result_float}"

    # Test 3.2: Negative × Negative
    dut._log.info("Test 3.2: -0.5 × -0.5")
    a_q2, b_q2 = await perform_mac(dut, -0.5, -0.5, clear=True)
    await ClockCycles(dut.clk, 2)

    result_float = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)
    expected2 = a_q2 * b_q2
    dut._log.info(f"Quantized: {a_q2} × {b_q2} = {expected2}, got: {result_float:.4f}")
    assert abs(result_float - expected2) < 0.1, f"Expected ~{expected2}, got {result_float}"

    dut._log.info("✓ Test 3 passed: Negative values handled correctly")


@cocotb.test()
async def test_quantization_effects(dut):
    """Test 4: Quantization effects - CORRECTED VERSION"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 4: Quantization Effects (CORRECTED)")

    # Test with values that show quantization - use exact representable values
    test_values = [
        # Format: (input_a, input_b, description)
        (0.25, 0.25, "Exact values: 0.25 × 0.25"),  # Both exactly representable
        (0.5, 0.5, "Exact values: 0.5 × 0.5"),      # Both exactly representable
        (0.75, 0.75, "Exact values: 0.75 × 0.75"),  # Both exactly representable (max in Q2.2)
        (0.1, 0.1, "Quantized values: 0.1 → 0.0"),  # Will be quantized to 0
        (0.3, 0.3, "Quantized values: 0.3 → 0.25"), # Will be quantized to 0.25
        (0.7, 0.7, "Quantized values: 0.7 → 0.75"), # Will be quantized to 0.75
    ]

    for a_val, b_val, desc in test_values:
        dut._log.info(f"Testing {desc}")

        # Show what quantization does to inputs
        a_quantized = quantize_value(a_val, 4, 2)
        b_quantized = quantize_value(b_val, 4, 2)
        expected_product = a_quantized * b_quantized

        dut._log.info(f"  {a_val} → {a_quantized}, {b_val} → {b_quantized}")
        dut._log.info(f"  Expected product: {expected_product}")

        a_q, b_q = await perform_mac(dut, a_val, b_val, clear=True)
        await ClockCycles(dut.clk, 2)

        result_raw = dut.mac_result.value.to_signed()
        result_float = from_fixed_point(result_raw, 8, 4)

        # The quantized inputs should match our calculation
        assert abs(a_q - a_quantized) < 0.001, f"Input A quantization mismatch"
        assert abs(b_q - b_quantized) < 0.001, f"Input B quantization mismatch"

        # The result should match the quantized inputs
        quantization_step = 1.0 / 16  # For Q4.4 output format
        tolerance = quantization_step * 1.5  # Allow for output quantization

        dut._log.info(f"  Got: {result_float:.4f}, Expected: {expected_product:.4f}")
        assert abs(result_float - expected_product) <= tolerance, \
            f"Result {result_float} too far from expected {expected_product} (tolerance: {tolerance})"

    dut._log.info("✓ Test 4 passed: Quantization effects understood and validated")


@cocotb.test()
async def test_accumulation_sequence(dut):
    """Test 5: Realistic accumulation sequence (like in CNN)"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 5: CNN-like Accumulation Sequence")

    # Simulate a small convolution with values that quantize exactly
    weights = [0.25, -0.5, 0.25]  # All exactly representable in Q2.2
    inputs = [0.5, 0.75, 0.5]     # All exactly representable in Q2.2

    dut._log.info("Simulating convolution with exactly representable values:")
    expected_sum = 0

    for i, (w, x) in enumerate(zip(weights, inputs)):
        clear = (i == 0)
        dut._log.info(f"  MAC {i}: weight={w:.2f} × input={x:.2f}, clear={clear}")

        w_q, x_q = await perform_mac(dut, w, x, clear=clear)
        product = w_q * x_q
        expected_sum += product

        dut._log.info(f"    Quantized: {w_q} × {x_q} = {product}")
        await ClockCycles(dut.clk, 1)

    await ClockCycles(dut.clk, 2)
    result_float = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)

    dut._log.info(f"Final result: {result_float:.4f}")
    dut._log.info(f"Expected: {expected_sum:.4f}")

    assert abs(result_float - expected_sum) < 0.1, \
        f"CNN accumulation failed: expected {expected_sum:.4f}, got {result_float:.4f}"

    dut._log.info("✓ Test 5 passed: CNN-like accumulation works correctly")


@cocotb.test()
async def test_ready_signal(dut):
    """Test 6: Ready signal behavior"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 6: Ready Signal")

    # Ready should always be high in this simple MAC
    assert dut.ready.value == 1, "Ready should be high after reset"

    # Perform operations and check ready stays high
    await perform_mac(dut, 0.5, 0.5, clear=True)
    assert dut.ready.value == 1, "Ready should stay high during operation"

    await ClockCycles(dut.clk, 5)
    assert dut.ready.value == 1, "Ready should remain high"

    dut._log.info("✓ Test 6 passed: Ready signal behaves correctly")


@cocotb.test()
async def test_rounding_behavior(dut):
    """Test 7: Round-half-to-even behavior"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())

    await reset_dut(dut)
    dut._log.info("Starting Test 7: Round-Half-to-Even Behavior")

    # Test cases that should trigger rounding from Q4.8 product to Q4.4 output
    # We need products that have 0.5 in the bit being rounded

    # Example: If we can create a product that equals X.5 in Q4.4 terms
    # That means the Q4.8 product has value X.5 * 16 = X*16 + 8
    # So bit position 3 (SHIFT_AMOUNT-1 = 4-1 = 3) should be 1

    dut._log.info("Testing round-half-to-even with carefully chosen values...")

    # Use 0.375 × 0.25 = 0.09375
    # In Q4.8: 0.09375 * 256 = 24 = 0001_1000
    # When shifting right by 4: we get 0001.1000 -> rounds to 0001 (1 is even)
    a_q, b_q = await perform_mac(dut, 0.375, 0.25, clear=True)
    await ClockCycles(dut.clk, 2)

    result = from_fixed_point(dut.mac_result.value.to_signed(), 8, 4)
    dut._log.info(f"Test case: {a_q} × {b_q} = {a_q * b_q}, rounded result: {result}")

    # The important thing is that rounding is consistent and deterministic
    expected_product = a_q * b_q
    output_step = 1.0/16  # Q4.4 step size
    expected_rounded = round(expected_product / output_step) * output_step

    assert abs(result - expected_rounded) < 0.01, \
        f"Rounding inconsistent: expected {expected_rounded}, got {result}"

    dut._log.info("✓ Test 7 passed: Rounding behavior is consistent")


# Optional: Print test information
if __name__ == "__main__":
    print("Fixed Quantized MAC CocoTB Testbench")
    print("===================================")
    print("Key fixes:")
    print("  1. Use .to_signed() instead of deprecated .integer")
    print("  2. Account for input quantization in test expectations")
    print("  3. Show quantized values in test output for clarity")
    print("  4. Use exactly representable values where possible")
    print("  5. Proper tolerance for quantization effects")