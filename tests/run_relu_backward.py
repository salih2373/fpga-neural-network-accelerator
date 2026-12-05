#!/usr/bin/env python3
"""
Runner for ReLU backward pass tests
"""

from pathlib import Path
from cocotb_tools.runner import get_runner

def test_relu_backward():
    """Run ReLU backward pass tests"""

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # VHDL files are in project root
    vhdl_dir = project_root

    # Create runner
    runner = get_runner("ghdl")

    # Build the design
    runner.build(
        sources=[
            vhdl_dir / "relu_simple.vhd",
        ],
        hdl_toplevel="relu_simple",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],
    )

    # Run tests
    runner.test(
        hdl_toplevel="relu_simple",
        test_args=['--std=08'],
        test_module="test_relu_backward",
        testcase=None,  # Run all tests
        waves=True,
        parameters={
            'NUM_CHANNELS': 4,
            'DATA_WIDTH': 8,
            'FRAC_BITS': 4,
        }
    )

if __name__ == "__main__":
    test_relu_backward()
    print("\n" + "="*60)
    print("Test completed! View waveforms with:")
    print("gtkwave sim_build/relu_simple.ghw")
    print("="*60)
