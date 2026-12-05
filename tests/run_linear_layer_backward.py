"""
Runner for linear_layer backward pass tests
"""

from pathlib import Path
from cocotb_tools.runner import get_runner

def test_linear_layer_backward():
    """Run linear layer backward pass tests"""

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # VHDL files are in project root
    vhdl_dir = project_root

    # Create runner
    runner = get_runner("ghdl")

    # Build the design
    runner.build(
        sources=[
            vhdl_dir / "conv1d_multichannel.vhd",  # Contains counter_pkg
            vhdl_dir / "quantized_mac.vhd",
            vhdl_dir / "linear_layer.vhd",
        ],
        hdl_toplevel="linear_layer",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Run tests
    runner.test(
        hdl_toplevel="linear_layer",
        test_args=['--std=08'],
        test_module="test_linear_layer_backward",
        testcase=None,  # Run all tests
        waves=True,
        parameters={
            'INPUT_SIZE': 8,
            'OUTPUT_SIZE': 4,
            'INPUT_WIDTH': 8,
            'WEIGHT_WIDTH': 8,
            'OUTPUT_WIDTH': 16,
            'ACCUM_WIDTH': 32,
            'INPUT_FRAC_BITS': 4,
            'WEIGHT_FRAC_BITS': 4,
            'OUTPUT_FRAC_BITS': 4,
            'ENABLE_BACKWARD_G': True  # Enable backward pass
        }
    )

if __name__ == "__main__":
    test_linear_layer_backward()
    print("\n" + "="*60)
    print("Test completed! View waveforms with:")
    print("gtkwave sim_build/linear_layer.ghw")
    print("="*60)
