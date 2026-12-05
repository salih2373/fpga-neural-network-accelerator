#!/usr/bin/env python3
"""
Simple runner script for the quantized MAC CocoTB tests
Run this to execute all tests on your quantized_mac_enhanced design
"""

import os
from pathlib import Path
from cocotb_tools.runner import get_runner

def run_tests():
    """Run all CocoTB tests for the quantized MAC"""

    # Get paths
    test_dir = Path(__file__).parent
    project_root = test_dir.parent  # VHDL files are in project root
    vhdl_dir = project_root

    # Create the runner (using GHDL for VHDL)
    runner = get_runner("ghdl")

    # Build arguments
    runner.build(
        sources=[
            vhdl_dir / "quantized_mac.vhd",  # Your MAC design
        ],
        hdl_toplevel="quantized_mac",
        build_dir=project_root / "sim_build",
        build_args=["--std=08"],  # VHDL-2008 standard
    )

    # Test arguments
    runner.test(
        hdl_toplevel="quantized_mac",
        test_args=['--std=08'],
        test_module="test_quantized_mac",  # Name of the test file (without .py)
        testcase=None,  # Run all tests, or specify specific test
        waves=True,
    )


if __name__ == "__main__":
    run_tests()