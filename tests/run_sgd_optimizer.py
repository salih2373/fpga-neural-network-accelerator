"""
Test runner for SGD Optimizer
"""

from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests():
    """Run SGD optimizer tests"""

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent

    # Get simulator
    runner = get_runner("ghdl")

    # Build VHDL sources
    runner.build(
        sources=[
            project_root / "conv1d_multichannel.vhd",  # Contains counter_pkg
            project_root / "sgd_optimizer.vhd",
        ],
        hdl_toplevel="sgd_optimizer",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Run tests
    runner.test(
        hdl_toplevel="sgd_optimizer",
        test_module="test_sgd_optimizer",
        test_args=['--std=08'],
        waves=True,
    )

if __name__ == "__main__":
    run_tests()
