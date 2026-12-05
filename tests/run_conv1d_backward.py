"""
Runner for Conv1D Trainable Backward Pass Tests.

Tests the VHDL implementation of conv1d backward pass.
"""

from pathlib import Path
from cocotb_tools.runner import get_runner


def run_test():
    sim = "ghdl"
    runner = get_runner(sim)

    project_root = Path(__file__).parent.parent

    # Need to include conv1d_multichannel.vhd for shift_register entity
    runner.build(
        sources=[
            project_root / "conv1d_multichannel.vhd",  # Contains shift_register
            project_root / "quantized_mac.vhd",
            project_root / "conv1d_multichannel_mux_v1_trainable.vhd",
        ],
        hdl_toplevel="conv1d_multichannel_mux_v1_trainable",
        build_dir=project_root / "sim_build",
        always=True,
        parameters={
            "ENABLE_BACKWARD_G": True,
            "DEBUG_G": True,
            # Q8.8 precision
            "INPUT_WIDTH": 16,
            "KERNEL_WIDTH": 16,
            "OUTPUT_WIDTH": 16,
            "ACCUM_WIDTH": 32,
            "INPUT_A_FRAC_BITS": 8,
            "INPUT_B_FRAC_BITS": 8,
            "OUTPUT_FRAC_BITS": 8,
            # Architecture
            "INPUT_CHANNELS": 2,
            "OUTPUT_CHANNELS": 5,
            "KERNEL_SIZE": 3,
            "NUM_MAC_UNITS": 2,
        },
        build_args=["--std=08"]
    )

    runner.test(
        hdl_toplevel="conv1d_multichannel_mux_v1_trainable",
        test_args=['--std=08'],
        test_module="test_conv1d_backward",
        waves=True,
    )


if __name__ == "__main__":
    print("=" * 70)
    print("Conv1D Trainable Backward Pass Test")
    print("=" * 70)
    print()
    print("Tests:")
    print("  1. test_forward_pass_still_works - Verify forward pass unchanged")
    print("  2. test_backward_pass_simple - Simple backward pass validation")
    print("  3. test_backward_pass_pytorch_validation - PyTorch comparison")
    print()
    print("Configuration:")
    print("  - INPUT_CHANNELS = 2")
    print("  - OUTPUT_CHANNELS = 5")
    print("  - KERNEL_SIZE = 3")
    print("  - NUM_MAC_UNITS = 2 (time-multiplexed backward)")
    print("  - Precision: Q8.8 (16-bit, 8 fractional bits)")
    print()
    print("Backward pass strategy: Option B (Time-Multiplexed)")
    print("  - Reuses 2 MACs for grad_input (3 time slots needed)")
    print("  - Combinational multipliers for grad_weight")
    print("  - Passthrough for grad_bias")
    print()
    print("Starting tests...")
    print("=" * 70)
    print()

    run_test()
