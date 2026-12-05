"""
CocoTB Runner for Elastic Buffer Tests (2→3 @ 8-bit)
"""
from cocotb_tools.runner import get_runner

def run_test():
    """
    Run elastic buffer test for 2→3 @ 8-bit configuration
    """
    sim = "ghdl"
    runner = get_runner(sim)

    # Build and test arguments for GHDL
    build_args = ["--std=08"]
    test_args = ["--std=08", "-gNUM_VALUES_IN=2", "-gNUM_VALUES_OUT=3", "-gBITWIDTH=8"]

    print("🧪 Testing Elastic Buffer: 2→3 @ 8-bit")

    runner.build(
        sources=["elastic_buffer.vhd"],
        hdl_toplevel="elastic_buffer",
        always=True,
        build_args=build_args
    )

    runner.test(
        hdl_toplevel="elastic_buffer",
        test_args=test_args,
        test_module="test_elastic_buffer",
        waves=True
    )

if __name__ == "__main__":
    run_test()