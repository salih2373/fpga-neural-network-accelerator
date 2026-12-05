"""
Runner for Conv1D Backward Pass Standalone Tests.

Tests the VHDL implementation of conv1d_backward.vhd (separate backward module).
"""

from pathlib import Path
from cocotb_tools.runner import get_runner


def run_test():
    sim = "ghdl"
    runner = get_runner(sim)

    project_root = Path(__file__).parent.parent

    # Need conv1d_multichannel.vhd for shift_register entity (used by quantized_mac dependency)
    # and quantized_mac.vhd for MAC units
    runner.build(
        sources=[
            project_root / "conv1d_multichannel.vhd",  # Contains counter_pkg, shift_register
            project_root / "quantized_mac.vhd",
            project_root / "conv1d_backward.vhd",
        ],
        hdl_toplevel="conv1d_backward",
        build_dir=project_root / "sim_build",
        always=True,
        parameters={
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
        hdl_toplevel="conv1d_backward",
        test_args=['--std=08'],
        test_module="test_conv1d_backward_standalone",
        waves=True,
    )


if __name__ == "__main__":
    print("=" * 70)
    print("Conv1D Backward Pass Standalone Test")
    print("=" * 70)
    print()
    print("This tests the SEPARATE backward module (conv1d_backward.vhd)")
    print()
    print("Tests:")
    print("  1. test_backward_simple - Simple backward pass validation")
    print("  2. test_backward_pytorch_validation - PyTorch comparison")
    print("  3. test_multiple_backward_passes - Consecutive operations")
    print()
    print("Configuration:")
    print("  - INPUT_CHANNELS = 2")
    print("  - OUTPUT_CHANNELS = 5")
    print("  - KERNEL_SIZE = 3")
    print("  - NUM_MAC_UNITS = 2 (time-multiplexed)")
    print("  - Precision: Q8.8 (16-bit, 8 fractional bits)")
    print()
    print("Architecture: Option A (Separate Module)")
    print("  - conv1d_multichannel_mux_v1.vhd: Forward only (unchanged)")
    print("  - conv1d_backward.vhd: Backward only (this test)")
    print("  - Pros: Clean separation, easier testing")
    print("  - Cons: Kernel weights duplicated in both modules")
    print()
    print("Starting tests...")
    print("=" * 70)
    print()

    run_test()
