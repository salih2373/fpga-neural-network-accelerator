"""
Test runner for MSE Loss Function
"""

from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests():
    """Run MSE loss tests"""

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    # Get simulator
    runner = get_runner("ghdl")

    # Build VHDL sources
    runner.build(
        sources=[
            project_root / "conv1d_multichannel.vhd",  # Contains counter_pkg
            project_root / "mse_loss.vhd",
        ],
        hdl_toplevel="mse_loss",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Run tests
    runner.test(
        hdl_toplevel="mse_loss",
        test_module="test_mse_loss",
        test_args=['--std=08'],
        waves=True,
    )

if __name__ == "__main__":
    run_tests()
