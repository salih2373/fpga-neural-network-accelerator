"""
Test MSE Loss Function

Tests the Mean Squared Error (MSE) loss computation and gradient generation.
Validates against PyTorch's MSE loss and autograd.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import torch
import torch.nn.functional as F

# Fixed-point configuration
NUM_OUTPUTS = 2
DATA_WIDTH = 16
LOSS_WIDTH = 32
DATA_FRAC_BITS = 4
LOSS_FRAC_BITS = 8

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

async def compute_loss(dut, predictions, targets):
    """
    Send predictions and targets, get loss and gradients back.

    Args:
        predictions: List of float values
        targets: List of float values

    Returns:
        (loss_value, gradients) where gradients is a list of floats
    """
    # Wait for ready
    await RisingEdge(dut.clk)
    while dut.ready.value == 0:
        await RisingEdge(dut.clk)

    # Pack predictions and targets into vectors
    pred_vector = 0
    target_vector = 0

    for i in range(NUM_OUTPUTS):
        pred_fixed = float_to_fixed(predictions[i], DATA_FRAC_BITS, DATA_WIDTH)
        target_fixed = float_to_fixed(targets[i], DATA_FRAC_BITS, DATA_WIDTH)

        pred_vector |= (pred_fixed << (i * DATA_WIDTH))
        target_vector |= (target_fixed << (i * DATA_WIDTH))

    # Send to DUT
    dut.prediction_vector.value = pred_vector
    dut.target_vector.value = target_vector
    dut.compute_valid.value = 1

    await RisingEdge(dut.clk)
    dut.compute_valid.value = 0

    # Wait for loss_valid
    loss_value = None
    timeout = 100
    cycles = 0
    while cycles < timeout:
        await RisingEdge(dut.clk)
        if dut.loss_valid.value == 1:
            loss_value = fixed_to_float(int(dut.loss_value.value), LOSS_FRAC_BITS, LOSS_WIDTH)
            break
        cycles += 1

    if loss_value is None:
        raise RuntimeError("Timeout waiting for loss_valid")

    # Wait for grad_valid
    gradients = None
    timeout = 100
    cycles = 0
    while cycles < timeout:
        await RisingEdge(dut.clk)
        if dut.grad_valid.value == 1:
            # Extract gradients from vector
            grad_vector = int(dut.grad_prediction_vector.value)
            gradients = []
            for i in range(NUM_OUTPUTS):
                grad_fixed = (grad_vector >> (i * DATA_WIDTH)) & ((1 << DATA_WIDTH) - 1)
                gradients.append(fixed_to_float(grad_fixed, DATA_FRAC_BITS, DATA_WIDTH))
            break
        cycles += 1

    if gradients is None:
        raise RuntimeError("Timeout waiting for grad_valid")

    return loss_value, gradients


@cocotb.test()
async def test_mse_loss_basic(dut):
    """Test basic MSE loss computation"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Test case: predictions = [2.0, -1.0], targets = [1.0, 0.0]
    # Error = [1.0, -1.0]
    # Squared error = [1.0, 1.0]
    # Loss = 1.0 + 1.0 = 2.0
    # Gradient = 2 × error = [2.0, -2.0]

    predictions = [2.0, -1.0]
    targets = [1.0, 0.0]

    loss_hw, grad_hw = await compute_loss(dut, predictions, targets)

    # PyTorch reference
    pred_torch = torch.tensor(predictions, dtype=torch.float32, requires_grad=True)
    target_torch = torch.tensor(targets, dtype=torch.float32)

    # MSE loss without reduction (sum instead of mean)
    loss_torch = F.mse_loss(pred_torch, target_torch, reduction='sum')
    loss_torch.backward()

    grad_torch = pred_torch.grad

    # Compare (allow some tolerance for fixed-point quantization)
    loss_error = abs(loss_hw - loss_torch.item())
    print(f"\n=== Basic MSE Loss Test ===")
    print(f"Predictions: {predictions}")
    print(f"Targets: {targets}")
    print(f"Loss - HW: {loss_hw:.4f}, PyTorch: {loss_torch.item():.4f}, Error: {loss_error:.4f}")

    for i in range(NUM_OUTPUTS):
        grad_error = abs(grad_hw[i] - grad_torch[i].item())
        print(f"Gradient[{i}] - HW: {grad_hw[i]:.4f}, PyTorch: {grad_torch[i].item():.4f}, Error: {grad_error:.4f}")

    # Tolerance based on fixed-point precision
    loss_tolerance = 0.5  # Loss has more bits of precision
    grad_tolerance = 0.5  # Gradients use DATA_FRAC_BITS

    assert loss_error < loss_tolerance, f"Loss error {loss_error} exceeds tolerance {loss_tolerance}"

    for i in range(NUM_OUTPUTS):
        grad_error = abs(grad_hw[i] - grad_torch[i].item())
        assert grad_error < grad_tolerance, f"Gradient[{i}] error {grad_error} exceeds tolerance {grad_tolerance}"

    print("✅ Test PASSED")


@cocotb.test()
async def test_mse_loss_zero_error(dut):
    """Test MSE loss when predictions match targets (zero error)"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    # Perfect predictions
    predictions = [1.5, -2.0]
    targets = [1.5, -2.0]

    loss_hw, grad_hw = await compute_loss(dut, predictions, targets)

    print(f"\n=== Zero Error Test ===")
    print(f"Predictions: {predictions}")
    print(f"Targets: {targets}")
    print(f"Loss: {loss_hw:.4f} (should be ~0)")
    print(f"Gradients: {grad_hw} (should be ~[0, 0])")

    # Loss should be very close to zero
    assert abs(loss_hw) < 0.5, f"Loss {loss_hw} should be close to zero"

    # Gradients should be very close to zero
    for i in range(NUM_OUTPUTS):
        assert abs(grad_hw[i]) < 0.5, f"Gradient[{i}] {grad_hw[i]} should be close to zero"

    print("✅ Test PASSED")


@cocotb.test()
async def test_mse_loss_pytorch_validation(dut):
    """Test multiple random cases against PyTorch"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    import random
    random.seed(42)

    test_cases = [
        ([3.0, -2.5], [1.0, -1.0]),
        ([0.5, 0.5], [-0.5, -0.5]),
        ([4.0, 2.0], [0.0, 0.0]),
        ([-1.0, -3.0], [-2.0, -1.0]),
    ]

    print(f"\n=== PyTorch Validation Test ===")

    for idx, (predictions, targets) in enumerate(test_cases):
        loss_hw, grad_hw = await compute_loss(dut, predictions, targets)

        # PyTorch reference
        pred_torch = torch.tensor(predictions, dtype=torch.float32, requires_grad=True)
        target_torch = torch.tensor(targets, dtype=torch.float32)

        loss_torch = F.mse_loss(pred_torch, target_torch, reduction='sum')
        loss_torch.backward()
        grad_torch = pred_torch.grad

        loss_error = abs(loss_hw - loss_torch.item())

        print(f"\nTest case {idx+1}:")
        print(f"  Predictions: {predictions}")
        print(f"  Targets: {targets}")
        print(f"  Loss - HW: {loss_hw:.4f}, PyTorch: {loss_torch.item():.4f}, Error: {loss_error:.4f}")

        loss_tolerance = 0.5
        grad_tolerance = 0.5

        assert loss_error < loss_tolerance, f"Loss error {loss_error} exceeds tolerance"

        for i in range(NUM_OUTPUTS):
            grad_error = abs(grad_hw[i] - grad_torch[i].item())
            print(f"  Gradient[{i}] - HW: {grad_hw[i]:.4f}, PyTorch: {grad_torch[i].item():.4f}, Error: {grad_error:.4f}")
            assert grad_error < grad_tolerance, f"Gradient[{i}] error {grad_error} exceeds tolerance"

    print("\n✅ All validation tests PASSED")


@cocotb.test()
async def test_mse_loss_back_to_back(dut):
    """Test back-to-back loss computations"""

    # Start clock
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())

    # Reset
    await reset_dut(dut)

    print(f"\n=== Back-to-Back Computation Test ===")

    # First computation
    predictions1 = [1.0, 2.0]
    targets1 = [0.5, 1.5]

    loss1, grad1 = await compute_loss(dut, predictions1, targets1)
    print(f"First computation - Loss: {loss1:.4f}, Gradients: {grad1}")

    # Second computation (immediately after)
    predictions2 = [3.0, -1.0]
    targets2 = [2.0, 0.0]

    loss2, grad2 = await compute_loss(dut, predictions2, targets2)
    print(f"Second computation - Loss: {loss2:.4f}, Gradients: {grad2}")

    # Verify both are reasonable (non-zero and different)
    assert abs(loss1 - loss2) > 0.1, "Losses should be different"
    assert abs(grad1[0] - grad2[0]) > 0.1, "Gradients should be different"

    print("✅ Test PASSED")


if __name__ == "__main__":
    print("Run this test using: python tests/run_mse_loss.py")
