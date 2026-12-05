"""
CocoTB test for SKELETON_CNN - Direct skeleton interface test (VHDL-only, GHDL)

Tests the CNN inference skeleton by directly driving its ports,
bypassing the UART middleware (which is Verilog and can't be mixed
with GHDL). The UART integration is verified on real hardware.

Protocol:
  Phase 1 - Load weights:
    Write ADR 0-39:  Conv weights (8ch x 5 kernel)
    Write ADR 40-47: Linear weights (8 values)
    Write ADR 48:    Linear bias
    TRGG_START_CALC: Finish weight loading

  Phase 2 - Send samples & run inference:
    Write ADR 0-63:  ECG input samples (64 values, Q8.8)
    TRGG_START_CALC: Start CNN inference
    Wait for RDY
    Read DATA_OUT for prediction
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np
from pathlib import Path


# ============================================================================
# Configuration (must match skeleton_cnn.vhd generics)
# ============================================================================

INPUT_LENGTH = 64
CONV_OUTPUT_CH = 8
KERNEL_SIZE = 5
LINEAR_OUTPUT = 1
DATA_WIDTH = 16
FRAC_BITS = 8

NUM_CONV_WEIGHTS = CONV_OUTPUT_CH * 1 * KERNEL_SIZE  # 40
NUM_LINEAR_WEIGHTS = LINEAR_OUTPUT * CONV_OUTPUT_CH    # 8
NUM_LINEAR_BIAS = LINEAR_OUTPUT                        # 1
TOTAL_WEIGHTS = NUM_CONV_WEIGHTS + NUM_LINEAR_WEIGHTS + NUM_LINEAR_BIAS  # 49

# Path to pretrained weights
DATA_DIR = Path('/home/salih/PycharmProjects/cocotb_testing/data/ECG5000')


# ============================================================================
# Fixed-Point Conversion
# ============================================================================

def float_to_fixed(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    """Convert float to fixed-point integer (signed, two's complement)"""
    max_val = 2**(width-1) - 1
    min_val = -2**(width-1)
    fixed = int(round(value * (2**frac_bits)))
    fixed = max(min_val, min(max_val, fixed))
    if fixed < 0:
        fixed += 2**width  # Two's complement for VHDL
    return fixed


def fixed_to_float(value, frac_bits=FRAC_BITS, width=DATA_WIDTH):
    """Convert fixed-point integer to float (signed)"""
    if value >= 2**(width-1):
        value -= 2**width
    return value / (2**frac_bits)


# ============================================================================
# Skeleton Interface Helpers
# ============================================================================

async def reset_skeleton(dut):
    """Reset the skeleton"""
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.TRGG_START_CALC.value = 0
    dut.RnW.value = 1  # Read mode (idle)
    dut.ADR.value = 0
    dut.DATA_IN.value = 0

    for _ in range(10):
        await RisingEdge(dut.CLK_SYS)

    dut.RSTN.value = 1
    dut.EN.value = 1
    await RisingEdge(dut.CLK_SYS)
    await RisingEdge(dut.CLK_SYS)


async def write_to_skeleton(dut, address, data):
    """Write a value to the skeleton via ADR/DATA_IN/RnW interface"""
    dut.RnW.value = 0  # Write mode
    dut.ADR.value = address
    dut.DATA_IN.value = data
    await RisingEdge(dut.CLK_SYS)
    dut.RnW.value = 1  # Back to read mode
    await RisingEdge(dut.CLK_SYS)


async def trigger_start(dut):
    """Pulse TRGG_START_CALC for one clock cycle"""
    dut.TRGG_START_CALC.value = 1
    await RisingEdge(dut.CLK_SYS)
    dut.TRGG_START_CALC.value = 0
    await RisingEdge(dut.CLK_SYS)


# ============================================================================
# Data Loading
# ============================================================================

def load_pretrained_weights():
    """Load PyTorch pretrained weights and flatten for skeleton protocol"""
    weights = np.load(DATA_DIR / 'pytorch_weights.npz')
    conv_w = weights['conv_weights']    # shape (8, 1, 5)
    linear_w = weights['linear_weights']  # shape (1, 8)
    linear_b = weights['linear_bias']     # shape (1,)
    return conv_w, linear_w, linear_b


def flatten_weights(conv_w, linear_w, linear_b):
    """Flatten weights into address-ordered list for skeleton protocol.
    ADR 0-39:  Conv weights (out_ch * KERNEL_SIZE + kernel_pos)
    ADR 40-47: Linear weights
    ADR 48:    Linear bias
    """
    weight_list = []

    # Conv weights: ADR 0-39
    for out_ch in range(conv_w.shape[0]):
        for k_pos in range(conv_w.shape[2]):
            weight_list.append(float_to_fixed(conv_w[out_ch, 0, k_pos]))

    # Linear weights: ADR 40-47
    for in_idx in range(linear_w.shape[1]):
        weight_list.append(float_to_fixed(linear_w[0, in_idx]))

    # Linear bias: ADR 48
    weight_list.append(float_to_fixed(linear_b[0]))

    assert len(weight_list) == TOTAL_WEIGHTS
    return weight_list


def load_test_data():
    """Load ECG5000 test data"""
    X_test = np.load(DATA_DIR / 'X_test_real.npy')
    y_test = np.load(DATA_DIR / 'y_test_real.npy')
    return X_test, y_test


# ============================================================================
# Test: Basic skeleton functionality with pretrained weights
# ============================================================================

@cocotb.test()
async def test_skeleton_cnn_inference(dut):
    """
    Test SKELETON_CNN with pretrained PyTorch weights.

    Runs inference on a few ECG samples and checks:
    1. Weight loading protocol works
    2. Sample loading protocol works
    3. RDY signal asserts after inference
    4. Prediction output is reasonable
    """
    clock = Clock(dut.CLK_SYS, 10, units="ns")  # 100 MHz
    cocotb.start_soon(clock.start())

    await reset_skeleton(dut)

    # =========================================================================
    # Verify header
    # =========================================================================
    header = int(dut.DATA_HEAD.value)
    dut._log.info(f"Skeleton header: 0x{header:07X} (binary: {header:026b})")
    # Type 7 (NN) should be in top 4 bits
    dut_type = (header >> 22) & 0xF
    dut._log.info(f"  DUT type: {dut_type} (expected 7 = Neural Network)")
    assert dut_type == 7, f"Expected DUT type 7, got {dut_type}"

    # =========================================================================
    # Phase 1: Load weights
    # =========================================================================
    dut._log.info("=" * 60)
    dut._log.info("Phase 1: Loading pretrained weights")
    dut._log.info("=" * 60)

    conv_w, linear_w, linear_b = load_pretrained_weights()
    weight_list = flatten_weights(conv_w, linear_w, linear_b)

    dut._log.info(f"  Conv weights: {conv_w.shape} ({NUM_CONV_WEIGHTS} values)")
    dut._log.info(f"  Linear weights: {linear_w.shape} ({NUM_LINEAR_WEIGHTS} values)")
    dut._log.info(f"  Linear bias: {linear_b.shape} ({NUM_LINEAR_BIAS} value)")
    dut._log.info(f"  Total: {TOTAL_WEIGHTS} weights")

    # Write all weights to skeleton via ADR/DATA_IN
    for adr, w_val in enumerate(weight_list):
        await write_to_skeleton(dut, adr, w_val)

    dut._log.info("  All weights written to skeleton storage")

    # Trigger: finish weight loading, transition to sample mode
    await trigger_start(dut)
    dut._log.info("  TRGG_START_CALC: weight loading done, CNN released from reset")

    # Wait for weight loading FSM to complete (49 weights + overhead)
    for _ in range(60):
        await RisingEdge(dut.CLK_SYS)

    dut._log.info("  Weights loaded into CNN")

    # =========================================================================
    # Phase 2: Run inference on test samples
    # =========================================================================
    dut._log.info("=" * 60)
    dut._log.info("Phase 2: Running inference")
    dut._log.info("=" * 60)

    X_test, y_test = load_test_data()

    # Stratified sampling: equal class representation
    n_per_class = 10
    class0_idx = np.where(y_test == 0)[0]
    class1_idx = np.where(y_test == 1)[0]
    test_indices = np.concatenate([
        class0_idx[:n_per_class],
        class1_idx[:n_per_class]
    ])
    np.random.seed(42)
    np.random.shuffle(test_indices)

    num_samples = len(test_indices)
    correct = 0
    class_correct = {0: 0, 1: 0}
    class_total = {0: 0, 1: 0}

    dut._log.info(f"  Running {num_samples} samples ({n_per_class} per class)")

    for sample_num, sample_idx in enumerate(test_indices):
        x = X_test[sample_idx]
        y_true = int(y_test[sample_idx])

        # Write 64 input samples
        for i in range(INPUT_LENGTH):
            val = float_to_fixed(x[i])
            await write_to_skeleton(dut, i, val)

        # Trigger: start inference
        await trigger_start(dut)

        # Wait for RDY (inference complete)
        timeout = 10000
        inference_done = False
        for cycle in range(timeout):
            await RisingEdge(dut.CLK_SYS)
            if dut.RDY.value == 1:
                inference_done = True
                break

        if not inference_done:
            dut._log.error(f"  Sample {sample_num} (idx={sample_idx}): TIMEOUT after {timeout} cycles!")
            class_total[y_true] += 1
            continue

        # Read prediction
        prediction_raw = int(dut.DATA_OUT.value)
        prediction = fixed_to_float(prediction_raw)
        y_pred = 1 if prediction > 0.5 else 0
        match = "CORRECT" if y_pred == y_true else "WRONG"

        class_total[y_true] += 1
        if y_pred == y_true:
            correct += 1
            class_correct[y_true] += 1

        dut._log.info(
            f"  [{sample_num+1:2d}/{num_samples}] idx={sample_idx:4d}: "
            f"pred={prediction:.4f} -> class {y_pred}, "
            f"actual={y_true} [{match}] (cycles={cycle+1})"
        )

        # Reset skeleton for next inference (required: CNN needs reset between samples)
        dut.RSTN.value = 0
        for _ in range(5):
            await RisingEdge(dut.CLK_SYS)
        dut.RSTN.value = 1
        dut.EN.value = 1
        for _ in range(5):
            await RisingEdge(dut.CLK_SYS)

        # Reload weights (reset clears them)
        for adr, w_val in enumerate(weight_list):
            await write_to_skeleton(dut, adr, w_val)
        await trigger_start(dut)
        for _ in range(60):
            await RisingEdge(dut.CLK_SYS)

    # =========================================================================
    # Results
    # =========================================================================
    accuracy = correct / num_samples * 100
    class0_acc = class_correct[0] / class_total[0] * 100 if class_total[0] > 0 else 0
    class1_acc = class_correct[1] / class_total[1] * 100 if class_total[1] > 0 else 0

    dut._log.info("=" * 60)
    dut._log.info("RESULTS")
    dut._log.info("=" * 60)
    dut._log.info(f"  Overall: {correct}/{num_samples} correct ({accuracy:.1f}%)")
    dut._log.info(f"  Class 0 (Normal):   {class_correct[0]}/{class_total[0]} ({class0_acc:.1f}%)")
    dut._log.info(f"  Class 1 (Abnormal): {class_correct[1]}/{class_total[1]} ({class1_acc:.1f}%)")
    dut._log.info("=" * 60)

    # Sanity check: both classes should have some correct predictions
    assert class_correct[0] > 0, "No class 0 samples correct - skeleton may be broken"
    assert class_correct[1] > 0, "No class 1 samples correct - skeleton may be broken"
    dut._log.info("Skeleton CNN test PASSED")
