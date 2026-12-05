from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests():

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # VHDL files are in project root
    vhdl_dir = project_root

    # Create the runner (using GHDL for VHDL)
    runner = get_runner("ghdl")

    # Build arguments - ReLU needs conv1d_multichannel.vhd for counter_pkg
    runner.build(
        sources=[
            vhdl_dir / "conv1d_multichannel.vhd",  # For counter_pkg (contains clog2)
            vhdl_dir / "relu_simple.vhd",
        ],
        hdl_toplevel="relu_simple",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],  # VHDL-2008 standard
    )

    # Test arguments with generics matching test configuration
    runner.test(
        hdl_toplevel="relu_simple",
        test_args=['--std=08'],
        test_module="test_relu_simple",
        testcase=None,  # Run all tests
        waves=True,
        parameters={
            'NUM_CHANNELS': 4,
            'DATA_WIDTH': 8,
            'FRAC_BITS': 4
        }
    )


if __name__ == "__main__":
    run_tests()
