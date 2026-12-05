# FPGA Neural Network Accelerator

A time-multiplexed CNN accelerator for ECG classification, implemented in VHDL and verified on a Spartan-7 FPGA. Supports both on-chip training (backpropagation with SGD) and inference, achieving 93% accuracy on the ECG5000 dataset while using only 6% of FPGA resources.

## Key Results

| Metric | Value |
|--------|-------|
| Classification accuracy | 93% (ECG5000 binary) |
| LUT utilization | 1,908 / 32,600 (5.85%) |
| DSP usage | 4 / 120 (3.33%) |
| Total power | 88 mW |
| Inference latency | ~10 us @ 50 MHz |
| Energy per inference | 0.915 uJ |

## Architecture

```
ECG Input (1 ch x 64 samples, Q8.8 fixed-point)
    |
    v
Conv1D: 1 -> 8 channels, kernel=5, time-multiplexed (2 MACs)
    |
    v
ReLU (combinational, zero latency)
    |
    v
Elastic Buffer (streaming -> vector rate conversion)
    |
    v
Linear: 8 -> 1 (binary classifier)
    |
    v
Output: Normal / Abnormal heartbeat
```

**Time-multiplexing** shares 2 physical MAC units across 8 output channels using 4 time slots, reducing DSP usage by 60-75% with only ~8% latency overhead.

**Dual-mode operation:** the same hardware supports both training (forward + backward pass + SGD optimizer) and inference. Training hardware can be excluded at synthesis time via the `ENABLE_BACKWARD_G` generic for a 93% reduction in DSP usage.

## VHDL Components

| File | Description |
|------|-------------|
| `quantized_mac.vhd` | Fixed-point MAC with round-half-to-even and saturation |
| `conv1d_multichannel_mux_v1_trainable.vhd` | Time-multiplexed 1D convolution with backward pass |
| `linear_layer.vhd` | Fully-connected layer with backward pass |
| `relu_simple.vhd` | ReLU activation with backward pass |
| `mse_loss.vhd` | Mean Squared Error loss computation |
| `sgd_optimizer.vhd` | SGD weight updater |
| `elastic_buffer.vhd` | FIFO for streaming-to-vector rate conversion |
| `valid_pulse_filter.vhd` | Multi-cycle valid to single-cycle pulse converter |
| `cnn_training_system_real_inference.vhd` | Complete CNN with training and inference modes |
| `cnn_2conv_inference.vhd` | Two-convolution CNN for scaling study |
| `arty_s7_ecg_wrapper.vhd` | Top-level FPGA wrapper (buttons/LEDs) |
| `ecg_pretrained_weights_pkg.vhd` | Pretrained Q8.8 weights from PyTorch |
| `counter_pkg.vhd` | Shared utility package (clog2) |
| `tb_arty_s7_ecg_wrapper.vhd` | Testbench for FPGA wrapper |

## Time-Multiplexing: Resource vs Latency Trade-off

All 4 MAC configurations were synthesized and verified on hardware. Accuracy is identical across all configurations, confirming that time-multiplexing preserves computational correctness.

| MACs | LUTs | DSP48E1 | Power (W) | Timing Slack (ns) |
|------|------|---------|-----------|-------------------|
| 1 | 1,763 (5.41%) | 3 (2.50%) | 0.087 | +8.530 |
| **2** | **1,908 (5.85%)** | **4 (3.33%)** | **0.088** | **+7.906** |
| 4 | 2,063 (6.33%) | 6 (5.00%) | 0.090 | +8.286 |
| 8 | 2,464 (7.56%) | 10 (8.33%) | 0.094 | +6.492 |

The 2-MAC configuration is the sweet spot: 60% fewer DSPs than 8 MACs with only 8% latency increase.

## Fixed-Point Arithmetic

All computations use Q8.8 format (16-bit: 8 integer + 8 fractional bits) with 32-bit accumulators. The quantized MAC implements round-half-to-even rounding and saturation to prevent overflow.

## Running Tests

Requires Python 3.8+, [GHDL](https://github.com/ghdl/ghdl) (with `--std=08`), [cocotb](https://www.cocotb.org/), and cocotb-tools.

```bash
pip install cocotb cocotb-tools

# Individual component tests
python tests/run_quantized_mac.py
python tests/run_linear_layer_simple.py
python tests/run_linear_layer_backward.py
python tests/run_conv1d_multichannel_mux.py
python tests/run_relu_simple.py
python tests/run_relu_backward.py
python tests/run_mse_loss.py
python tests/run_sgd_optimizer.py
python tests/run_elastic_buffer.py

# CNN system tests
python tests/run_cnn_training_real.py
python tests/run_cnn_training_real_inference.py
```

## Project Structure

```
vhdl/              VHDL source files (14 components)
tests/             Cocotb testbenches and runner scripts
data/              ECG5000 dataset and preprocessing
vivado/            Synthesis constraints and reports
fpga_testing/      Hardware validation framework
```

## Target Hardware

- **FPGA:** Digilent Arty S7-50 (Xilinx Spartan-7, xc7s50csga324-1)
- **Clock:** 50 MHz (divided from 100 MHz board clock)
- **Synthesis tool:** Vivado 2025.1
