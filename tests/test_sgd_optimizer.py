"""
Test SGD Optimizer (Vanilla - No Momentum)

Tests the vanilla SGD parameter update:
  weight_new = weight_old - learning_rate × gradient

Validates against PyTorch's SGD optimizer (with momentum=0).
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import torch
import torch.optim as optim

# Fixed-point configuration
MAX_PARAMS = 64
PARAM_WIDTH = 16
GRAD_WIDTH = 16
PARAM_FRAC_BITS = 4
GRAD_FRAC_BITS = 4
LR_FRAC_BITS = 8

# Learning rate: 25/256 ≈ 0.0977
LEARNING_RATE = 25

def float_to_fixed(value, frac_bits, width):
    """Convert floating point to fixed-point"""
    fixed = int(value * (2 ** frac_bits))
    # Handle overflow with saturation
    max_val = (1 << (width - 1)) - 1
    min_val = -(1 << (width - 1))
    fixed = max(min_val, min(max_val, fixed))
    # Handle negative numbers (two's complement)
    if fixed < 0:
        fixed = (1 << width) + fixed
    return fixed

def fixed_to_float(value, frac_bits, width):
    """Convert fixed-point to floating point"""
    # Handle sign extension
    if value >= (1 << (width - 1)):
        value = value - (1 << width)
    return value / (2 ** frac_bits)

async def reset_dut(dut):
    """Reset the DUT"""
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)

async def update_parameter(dut, gradient, param_old, addr=0):
    """
    Perform one SGD parameter update.

    Args:
        gradient: Gradient value (float)
        param_old: Current parameter value (float)
        addr: Parameter address (int)

    Returns:
        param_new: Updated parameter value (float)
    """
    # Wait for ready
    await RisingEdge(dut.clk)
    while dut.ready.value == 0:
        await RisingEdge(dut.clk)

    # Convert to fixed-point
    grad_fixed = float_to_fixed(gradient, GRAD_FRAC_BITS, GRAD_WIDTH)
    param_fixed = float_to_fixed(param_old, PARAM_FRAC_BITS, PARAM_WIDTH)

    # Send to DUT
    dut.gradient_data.value = grad_fixed
    dut.param_in_data.value = param_fixed
    dut.param_addr.value = addr
    dut.update_valid.value = 1

    await RisingEdge(dut.clk)
    dut.update_valid.value = 0

    # Wait for output
    timeout = 100
    cycles = 0
    param_new = None

    while cycles < timeout:
        await RisingEdge(dut.clk)
        if dut.param_out_valid.value == 1:
            param_new_fixed = int(dut.param_out_data.value)
            param_new = fixed_to_float(param_new_fixed, PARAM_FRAC_BITS, PARAM_WIDTH)
            addr_out = int(dut.param_out_addr.value)
            assert addr_out == addr, f"Address mismatch: expected {addr}, got {addr_out}"
            break
        cycles += 1

    if param_new is None:
        raise RuntimeError("Timeout waiting for param_out_valid")

    return param_new


@cocotb.test()
async def test_sgd_single_update(dut):
    """Test single parameter update"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Test case: param = 5.0, gradient = 2.0, lr ≈ 0.0977
    # Expected: param_new = 5.0 - 0.0977 × 2.0 ≈ 4.8046

    param_old = 5.0
    gradient = 2.0
    lr = LEARNING_RATE / (2 ** LR_FRAC_BITS)

    param_new_hw = await update_parameter(dut, gradient, param_old, addr=0)

    # PyTorch reference
    param_torch = torch.tensor([param_old], dtype=torch.float32, requires_grad=True)
    optimizer = optim.SGD([param_torch], lr=lr, momentum=0.0)

    # Simulate gradient
    param_torch.grad = torch.tensor([gradient], dtype=torch.float32)

    # Perform update
    optimizer.step()

    param_new_torch = param_torch.item()

    # Compare
    error = abs(param_new_hw - param_new_torch)

    print(f"\n=== Single Parameter Update Test ===")
    print(f"Learning rate: {lr:.6f}")
    print(f"Param old: {param_old:.4f}")
    print(f"Gradient: {gradient:.4f}")
    print(f"Param new - HW: {param_new_hw:.4f}, PyTorch: {param_new_torch:.4f}, Error: {error:.4f}")

    # Tolerance based on fixed-point precision
    tolerance = 0.5

    assert error < tolerance, f"Error {error} exceeds tolerance {tolerance}"

    print("✅ Test PASSED")


@cocotb.test()
async def test_sgd_positive_negative_gradients(dut):
    """Test updates with positive and negative gradients"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    lr = LEARNING_RATE / (2 ** LR_FRAC_BITS)

    print(f"\n=== Positive/Negative Gradient Test ===")
    print(f"Learning rate: {lr:.6f}")

    # Test case 1: Positive gradient (should decrease parameter)
    param1 = 10.0
    grad1 = 5.0

    param_new1 = await update_parameter(dut, grad1, param1, addr=1)

    # PyTorch reference
    param_torch1 = torch.tensor([param1], requires_grad=True)
    optimizer1 = optim.SGD([param_torch1], lr=lr, momentum=0.0)
    param_torch1.grad = torch.tensor([grad1])
    optimizer1.step()

    error1 = abs(param_new1 - param_torch1.item())

    print(f"\nPositive gradient:")
    print(f"  Param: {param1:.4f} → {param_new1:.4f} (HW) vs {param_torch1.item():.4f} (PyTorch)")
    print(f"  Gradient: {grad1:.4f}, Error: {error1:.4f}")

    assert error1 < 0.5, f"Positive gradient error {error1} exceeds tolerance"

    # Test case 2: Negative gradient (should increase parameter)
    param2 = 10.0
    grad2 = -5.0

    param_new2 = await update_parameter(dut, grad2, param2, addr=2)

    # PyTorch reference
    param_torch2 = torch.tensor([param2], requires_grad=True)
    optimizer2 = optim.SGD([param_torch2], lr=lr, momentum=0.0)
    param_torch2.grad = torch.tensor([grad2])
    optimizer2.step()

    error2 = abs(param_new2 - param_torch2.item())

    print(f"\nNegative gradient:")
    print(f"  Param: {param2:.4f} → {param_new2:.4f} (HW) vs {param_torch2.item():.4f} (PyTorch)")
    print(f"  Gradient: {grad2:.4f}, Error: {error2:.4f}")

    assert error2 < 0.5, f"Negative gradient error {error2} exceeds tolerance"

    print("\n✅ Test PASSED")


@cocotb.test()
async def test_sgd_multiple_updates(dut):
    """Test multiple sequential updates (simulating training iterations)"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    lr = LEARNING_RATE / (2 ** LR_FRAC_BITS)

    print(f"\n=== Multiple Sequential Updates Test ===")
    print(f"Learning rate: {lr:.6f}")

    # Simulate 5 training iterations
    param_hw = 8.0
    gradients = [3.0, -1.0, 2.5, -0.5, 1.0]

    # PyTorch reference
    param_torch = torch.tensor([8.0], requires_grad=True)
    optimizer = optim.SGD([param_torch], lr=lr, momentum=0.0)

    print(f"\nStarting parameter: {param_hw:.4f}")

    for i, grad in enumerate(gradients):
        # Hardware update
        param_hw = await update_parameter(dut, grad, param_hw, addr=i % MAX_PARAMS)

        # PyTorch update
        optimizer.zero_grad()
        param_torch.grad = torch.tensor([grad])
        optimizer.step()

        error = abs(param_hw - param_torch.item())

        print(f"Iteration {i+1}: grad={grad:+.2f} → param_hw={param_hw:.4f}, param_torch={param_torch.item():.4f}, error={error:.4f}")

        assert error < 0.5, f"Iteration {i+1} error {error} exceeds tolerance"

    print(f"\nFinal parameter: HW={param_hw:.4f}, PyTorch={param_torch.item():.4f}")
    print("✅ Test PASSED")


@cocotb.test()
async def test_sgd_zero_gradient(dut):
    """Test update with zero gradient (parameter should not change)"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    print(f"\n=== Zero Gradient Test ===")

    param_old = 7.5
    gradient = 0.0

    param_new = await update_parameter(dut, gradient, param_old, addr=0)

    error = abs(param_new - param_old)

    print(f"Param old: {param_old:.4f}")
    print(f"Gradient: {gradient:.4f}")
    print(f"Param new: {param_new:.4f}")
    print(f"Change: {error:.4f} (should be ~0)")

    # Parameter should remain unchanged (within quantization error)
    assert error < 0.1, f"Parameter changed by {error} with zero gradient"

    print("✅ Test PASSED")


@cocotb.test()
async def test_sgd_different_addresses(dut):
    """Test updates to different parameter addresses"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    print(f"\n=== Different Addresses Test ===")

    # Update multiple parameters with different addresses
    test_params = [
        (0, 5.0, 1.0),   # addr=0, param=5.0, grad=1.0
        (10, 3.0, -2.0), # addr=10, param=3.0, grad=-2.0
        (63, -2.0, 0.5), # addr=63, param=-2.0, grad=0.5
    ]

    lr = LEARNING_RATE / (2 ** LR_FRAC_BITS)

    for addr, param_old, gradient in test_params:
        param_new = await update_parameter(dut, gradient, param_old, addr=addr)

        # Expected value
        expected = param_old - lr * gradient

        error = abs(param_new - expected)

        print(f"Addr {addr:2d}: param={param_old:+.2f}, grad={gradient:+.2f} → new={param_new:+.4f}, expected={expected:+.4f}, error={error:.4f}")

        assert error < 0.5, f"Address {addr} error {error} exceeds tolerance"

    print("✅ Test PASSED")


if __name__ == "__main__":
    print("Run this test using: python tests/run_sgd_optimizer.py")
