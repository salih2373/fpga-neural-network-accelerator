import os
from pathlib import Path
from cocotb_tools.runner import get_runner

def run_test():
    sim = "ghdl"
    runner = get_runner(sim)

    runner.build(
        sources=["conv1d_multichannel_multiplexed_v1.vhd"],
        hdl_toplevel="conv1d_multichannel_mux_v1",
        always=True,
        parameters={"DEBUG_G": True},
        build_args=["--std=08"]
    )

    runner.test(
        hdl_toplevel="conv1d_multichannel_mux_v1",
        test_args=['--std=08'],
        test_module="test_conv1d_multichannel_mux",
        waves=True
    )

if __name__ == "__main__":
    run_test()