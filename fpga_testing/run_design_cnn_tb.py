"""
Runner for SKELETON_CNN CocoTB test - Direct VHDL test with GHDL

Tests the CNN inference skeleton directly (bypassing UART middleware)
to verify the skeleton wrapper correctly interfaces with the CNN.

Usage:
    python elasticai/fpga_testing/tests/run_design_cnn_tb.py

To view waveforms:
    gtkwave build_sim/skeleton_cnn.ghw
"""

from pathlib import Path
from cocotb_tools.runner import get_runner


def run_tests():
    """Run SKELETON_CNN test with GHDL"""
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # elasticai/fpga_testing/
    cnn_dir = project_root / "design_fpga" / "05_cnn"

    runner = get_runner("ghdl")

    # All VHDL sources needed (order matters for GHDL - packages first)
    sources = [
        # Package with clog2 function (required by skeleton_cnn and sub-components)
        cnn_dir / "conv1d_multichannel.vhd",

        # Core components
        cnn_dir / "quantized_mac.vhd",
        cnn_dir / "valid_pulse_filter.vhd",

        # Network layers
        cnn_dir / "conv1d_multichannel_mux_v1_trainable.vhd",
        cnn_dir / "relu_simple.vhd",
        cnn_dir / "linear_layer.vhd",

        # Training components (needed even in inference mode for entity ports)
        cnn_dir / "mse_loss.vhd",
        cnn_dir / "sgd_optimizer.vhd",

        # CNN training/inference system
        cnn_dir / "cnn_training_system_real_inference.vhd",

        # Skeleton wrapper (the DUT)
        cnn_dir / "skeleton_cnn.vhd",
    ]

    # Verify all files exist
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing source file: {src}")

    build_dir = project_root.parent.parent.parent / "build_sim"

    print("=" * 60)
    print("SKELETON_CNN CocoTB Test (Direct VHDL, GHDL)")
    print("=" * 60)
    print(f"Top module: skeleton_cnn")
    print(f"Sources: {len(sources)} VHDL files")
    print(f"Build dir: {build_dir}")
    print("=" * 60)

    runner.build(
        sources=sources,
        hdl_toplevel="skeleton_cnn",
        build_dir=build_dir,
        build_args=["--std=08"],
    )

    runner.test(
        hdl_toplevel="skeleton_cnn",
        test_args=["--std=08"],
        test_module="elasticai.fpga_testing.tests.design_cnn_tb",
        waves=True,
        build_dir=build_dir,
    )


if __name__ == "__main__":
    run_tests()
