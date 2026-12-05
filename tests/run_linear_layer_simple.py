from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests():

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # VHDL files are in project root
    vhdl_dir = project_root

    # Create the runner (using GHDL for VHDL)
    runner = get_runner("ghdl")

    # Build arguments
    runner.build(
        sources=[
            vhdl_dir / "linear_layer.vhd",  # Your MAC design
        ],
        hdl_toplevel="linear_layer",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],  # VHDL-2008 standard
    )

    # Test arguments with generics matching test configuration
    runner.test(
        hdl_toplevel="linear_layer",
        test_args=['--std=08'],
        test_module="test_linear_layer_simple",  # Name of the test file (without .py)
        testcase=None,  # Run all tests, or specify specific test
        waves=True,
        parameters={
            'INPUT_SIZE': 3,
            'OUTPUT_SIZE': 2,
            'INPUT_WIDTH': 8,
            'WEIGHT_WIDTH': 8,
            'OUTPUT_WIDTH': 16,
            'ACCUM_WIDTH': 32,
            'INPUT_FRAC_BITS': 4,
            'WEIGHT_FRAC_BITS': 4,
            'OUTPUT_FRAC_BITS': 4
        }
    )


if __name__ == "__main__":
    run_tests()