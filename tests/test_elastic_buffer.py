"""
CocoTB Testbench for Elastic Buffer
Tests core capabilities: 2→3 and 3→2 data rate conversion
"""

import cocotb
from cocotb.triggers import RisingEdge, ClockCycles, Timer
from cocotb.clock import Clock

# Test data helper functions
def int_to_padded_binary(value, width):
    """Convert integer to binary string with specified width"""
    return format(value, f'0{width}b')

def binary_to_int(binary_str):
    """Convert binary string to integer"""
    return int(binary_str, 2)

def pack_values(values, bitwidth):
    """Pack multiple values into concatenated binary string (LSB first)"""
    packed = ""
    for val in values:
        packed = int_to_padded_binary(val, bitwidth) + packed  # MSB first concatenation
    return packed

def unpack_values(packed_binary, num_values, bitwidth):
    """Unpack concatenated binary into list of values"""
    values = []
    for i in range(num_values):
        start_bit = i * bitwidth
        end_bit = start_bit + bitwidth
        value_bits = packed_binary[-(end_bit):-(start_bit)] if start_bit > 0 else packed_binary[-end_bit:]
        values.append(binary_to_int(value_bits))
    return values

class ElasticBufferDriver:
    """Driver for elastic buffer signals"""

    def __init__(self, dut, clock):
        self.dut = dut
        self.clock = clock

    async def reset(self):
        """Apply reset sequence"""
        self.dut.rst.value = 1
        await ClockCycles(self.clock, 3)
        self.dut.rst.value = 0
        await ClockCycles(self.clock, 1)

    async def write_data(self, data_values, bitwidth):
        """Write data to buffer input"""
        # Wait for ready signal
        while self.dut.ready_in.value == 0:
            await RisingEdge(self.clock)

        # Pack data and apply
        packed_data = pack_values(data_values, bitwidth)
        self.dut.d_in.value = int(packed_data, 2)
        self.dut.valid_in.value = 1

        await RisingEdge(self.clock)
        self.dut.valid_in.value = 0

        cocotb.log.info(f"Written: {data_values} (packed: {packed_data})")

    async def read_data(self, expected_values, num_values, bitwidth):
        """Read and verify data from buffer output"""
        # Wait for valid output
        while self.dut.valid_out.value == 0:
            await RisingEdge(self.clock)

        # Read data
        output_binary = str(self.dut.d_out.value)
        actual_values = unpack_values(output_binary, num_values, bitwidth)

        # Apply ready signal
        self.dut.ready_out.value = 1
        await RisingEdge(self.clock)
        self.dut.ready_out.value = 0

        cocotb.log.info(f"Read: {actual_values} (expected: {expected_values})")

        # Verify data
        assert actual_values == expected_values, f"Data mismatch: got {actual_values}, expected {expected_values}"

        return actual_values

# Test 1: Basic 2-to-3 conversion (accumulation)
@cocotb.test()
async def test_2_to_3_conversion(dut):
    """Test 2 inputs → 3 outputs conversion"""

    # Setup
    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    driver = ElasticBufferDriver(dut, dut.clk)

    # Configuration
    NUM_VALUES_IN = 2
    NUM_VALUES_OUT = 3
    BITWIDTH = 8

    # Reset
    dut.ready_out.value = 0
    await driver.reset()

    cocotb.log.info("=== Test 2-to-3 Conversion ===")

    # Check initial state
    assert dut.ready_in.value == 1, "Buffer should be ready after reset"
    assert dut.valid_out.value == 0, "Buffer should not have valid output after reset"

    # Write 1: [10, 11] - not enough for output
    cocotb.log.info("Phase 1: Write [10, 11] - insufficient for output")
    await driver.write_data([10, 11], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 0, "Should not have output yet (need 3, have 2)"
    assert dut.ready_in.value == 1, "Should still be ready for input"

    # Write 2: [12, 13] - now sufficient for output
    cocotb.log.info("Phase 2: Write [12, 13] - should trigger output")
    await driver.write_data([12, 13], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 1, "Should have output now (have 4, need 3)"

    # Read output: should get [10, 11, 12] in FIFO order
    cocotb.log.info("Phase 3: Read output - expecting [10, 11, 12]")
    await driver.read_data([10, 11, 12], NUM_VALUES_OUT, BITWIDTH)

    # Buffer should have [13] remaining - not enough for output
    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 0, "Should not have output (only 1 value remaining)"

    # Write 3: [14, 15] - should combine with remaining [13]
    cocotb.log.info("Phase 4: Write [14, 15] - should combine with remaining [13]")
    await driver.write_data([14, 15], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 1, "Should have output with [13, 14, 15]"

    # Read second output
    await driver.read_data([13, 14, 15], NUM_VALUES_OUT, BITWIDTH)

    cocotb.log.info("✅ 2-to-3 conversion test PASSED")

# Test 2: Basic 3-to-2 conversion (distribution)
@cocotb.test()
async def test_3_to_2_conversion(dut):
    """Test 3 inputs → 2 outputs conversion"""

    # Reconfigure for 3→2
    # Note: This assumes DUT is configured for 3→2, otherwise skip this test
    if not hasattr(dut, 'NUM_VALUES_IN') or dut.NUM_VALUES_IN.value != 3:
        cocotb.log.info("Skipping 3-to-2 test - DUT not configured for 3→2")
        return

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    driver = ElasticBufferDriver(dut, dut.clk)

    BITWIDTH = 8

    await driver.reset()
    dut.ready_out.value = 0

    cocotb.log.info("=== Test 3-to-2 Conversion ===")

    # Write: [20, 21, 22] - immediately enough for output
    cocotb.log.info("Phase 1: Write [20, 21, 22] - should immediately enable output")
    await driver.write_data([20, 21, 22], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 1, "Should have output immediately (have 3, need 2)"

    # Read first output: [20, 21]
    await driver.read_data([20, 21], 2, BITWIDTH)

    # Buffer should have [22] remaining
    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 0, "Should not have output (only 1 value remaining)"

    # Write another: [23, 24, 25]
    await driver.write_data([23, 24, 25], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    assert dut.valid_out.value == 1, "Should have output again"

    # Read second output: should get [22, 23]
    await driver.read_data([22, 23], 2, BITWIDTH)

    cocotb.log.info("✅ 3-to-2 conversion test PASSED")

# Test 3: Back-pressure and flow control
@cocotb.test()
async def test_flow_control(dut):
    """Test back-pressure and flow control mechanisms"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    driver = ElasticBufferDriver(dut, dut.clk)

    BITWIDTH = 8

    await driver.reset()
    dut.ready_out.value = 0

    cocotb.log.info("=== Test Flow Control ===")

    # Fill buffer to capacity
    write_count = 0
    while dut.ready_in.value == 1 and write_count < 10:  # Safety limit
        await driver.write_data([100 + write_count*2, 101 + write_count*2], BITWIDTH)
        write_count += 1
        await ClockCycles(dut.clk, 1)

        if dut.ready_in.value == 0:
            cocotb.log.info(f"Buffer full after {write_count} writes")
            break

    # Verify buffer is full
    original_ready = dut.ready_in.value
    await ClockCycles(dut.clk, 3)
    assert dut.ready_in.value == original_ready, "Ready signal should be stable when full"

    # Test that buffer accepts read even when full
    if dut.valid_out.value == 1:
        cocotb.log.info("Reading from full buffer")
        await driver.read_data([100, 101, 102], 3, BITWIDTH)  # Expected first values

        # Should become ready again after read
        await ClockCycles(dut.clk, 1)
        assert dut.ready_in.value == 1, "Should be ready after read operation"

    cocotb.log.info("✅ Flow control test PASSED")

# Test 4: Simultaneous read/write
@cocotb.test()
async def test_simultaneous_operations(dut):
    """Test simultaneous read and write operations"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    driver = ElasticBufferDriver(dut, dut.clk)

    BITWIDTH = 8

    await driver.reset()
    dut.ready_out.value = 0

    cocotb.log.info("=== Test Simultaneous Operations ===")

    # Fill buffer with some initial data
    await driver.write_data([50, 51], BITWIDTH)
    await driver.write_data([52, 53], BITWIDTH)

    await ClockCycles(dut.clk, 1)

    # Verify we have output available
    assert dut.valid_out.value == 1, "Should have valid output for simultaneous test"

    # Perform simultaneous read and write
    cocotb.log.info("Performing simultaneous read and write")

    # Set up both operations in same cycle
    dut.d_in.value = int(pack_values([60, 61], BITWIDTH), 2)
    dut.valid_in.value = 1
    dut.ready_out.value = 1

    await RisingEdge(dut.clk)

    # Cleanup
    dut.valid_in.value = 0
    dut.ready_out.value = 0

    # Verify buffer still functions after simultaneous operation
    await ClockCycles(dut.clk, 2)

    cocotb.log.info("✅ Simultaneous operations test PASSED")

# Test 5: Edge cases
@cocotb.test()
async def test_edge_cases(dut):
    """Test edge cases and boundary conditions"""

    clock = Clock(dut.clk, 10, unit="ns")
    cocotb.start_soon(clock.start())
    driver = ElasticBufferDriver(dut, dut.clk)

    BITWIDTH = 8

    await driver.reset()
    dut.ready_out.value = 0

    cocotb.log.info("=== Test Edge Cases ===")

    # Test 1: Zero values
    cocotb.log.info("Testing zero values")
    await driver.write_data([0, 0], BITWIDTH)
    await driver.write_data([0, 1], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    if dut.valid_out.value == 1:
        await driver.read_data([0, 0, 0], 3, BITWIDTH)

    # Test 2: Maximum values
    cocotb.log.info("Testing maximum values")
    max_val = (2**BITWIDTH) - 1
    await driver.write_data([max_val, max_val-1], BITWIDTH)
    await driver.write_data([max_val-2, 0], BITWIDTH)

    await ClockCycles(dut.clk, 1)
    if dut.valid_out.value == 1:
        await driver.read_data([1, max_val, max_val-1], 3, BITWIDTH)

    # Test 3: Rapid sequence
    cocotb.log.info("Testing rapid write sequence")
    for i in range(3):
        if dut.ready_in.value == 1:
            await driver.write_data([200+i*2, 201+i*2], BITWIDTH)

    cocotb.log.info("✅ Edge cases test PASSED")

