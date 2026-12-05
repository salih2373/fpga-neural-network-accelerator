# FPGA Deployment Log: ECG Classifier on Arty S7

## Status: WORKING

**Date:** February 16, 2026
**Configuration:** 2-MAC time-multiplexed CNN
**Device:** Arty S7-50 (xc7s50csga324-1, Spartan-7)
**Tool:** Vivado 2025.1
**Clock:** 50 MHz (divided from 100 MHz board clock)

---

## Classification Results (Verified on Board)

| Sample | sw1 | sw0 | Expected | Actual | Result |
|--------|-----|-----|----------|--------|--------|
| 0      | 0   | 0   | Normal   | Normal (led0=OFF) | PASS |
| 1      | 0   | 1   | Normal   | Normal (led0=OFF) | PASS |
| 2      | 1   | 0   | Abnormal | Abnormal (led0=ON) | PASS |
| 3      | 1   | 1   | Abnormal | Abnormal (led0=ON) | PASS |

**Accuracy: 4/4 (100%)** — matches PyTorch reference model predictions.

---

## CNN Architecture

```
ECG Input (1ch x 64 samples, Q8.8 fixed-point)
    |
Conv1D: 1->8 channels, kernel=5, time-multiplexed (2 MACs)
    |
ReLU (combinational, zero latency)
    |
Linear: 8->1 (binary classification)
    |
Output: 0=Normal, 1=Abnormal
```

- **Total parameters:** 49 (conv: 40 weights, linear: 8 weights + 1 bias)
- **Pretrained weights:** Loaded from `ecg_pretrained_weights_pkg.vhd` at power-on
- **Inference only:** Backward pass hardware removed for deployment

---

## Final Resource Utilization (2-MAC, Inference Only)

| Resource        | Used  | Available | Utilization |
|-----------------|-------|-----------|-------------|
| Slice LUTs      | 1,908 | 32,600    | 5.85%       |
| Slice Registers | 3,023 | 65,200    | 4.64%       |
| DSP48E1         | 4     | 120       | 3.33%       |
| BRAM            | 0     | 75        | 0.00%       |
| Bonded IOB      | 12    | 210       | 5.71%       |

### Resource Reduction from Backward Pass Removal

| Resource   | Before (training) | After (inference) | Reduction |
|------------|-------------------|-------------------|-----------|
| DSP48E1    | 60 (78%)          | 4 (3.33%)         | **93%**   |
| Slice LUTs | 3,748 (11.5%)     | 1,908 (5.85%)     | **49%**   |
| Registers  | 4,448 (6.82%)     | 3,023 (4.64%)     | **32%**   |

---

## Timing Summary

| Clock Domain | Period (ns) | Frequency (MHz) | WNS (ns) | Failing Endpoints |
|--------------|-------------|------------------|-----------|-------------------|
| sys_clk_pin  | 10.000      | 100              | N/A       | 0                 |
| clk_50mhz   | 20.000      | 50               | **+7.906** | **0**            |

- **Total constrained endpoints:** 8,394
- **Unconstrained registers:** 0
- **All timing constraints met.**

---

## Power Estimate

| Component      | Power (W) |
|----------------|-----------|
| Dynamic        | 0.016     |
| Device Static  | 0.072     |
| **Total**      | **0.088** |

---

## Changes Made (from Initial Synthesis to Working Deployment)

### Problem

The initial 2-MAC build synthesized with ENABLE_BACKWARD_G=true, including unused backward-pass hardware (backward MACs, gradient multipliers). This caused:
- 80 failing timing endpoints at 100 MHz (WNS = -3.572 ns)
- All 4 samples misclassified as Abnormal on the FPGA board

### Change 1: Remove Backward Pass Hardware

**File:** `cnn_training_system_real_inference.vhd`

Set ENABLE_BACKWARD_G to false for both layers to prevent synthesis of unused training hardware:

```vhdl
-- Conv layer (line 343)
ENABLE_BACKWARD_G => false   -- was: true

-- Linear layer (line 414)
ENABLE_BACKWARD_G => false   -- was: true
```

### Change 2: Make Linear Layer Backward Hardware Conditional

**File:** `linear_layer.vhd`

The backward MACs and gradient multipliers in linear_layer.vhd were always synthesized regardless of ENABLE_BACKWARD_G. Wrapped them in conditional generate blocks:

```vhdl
-- Backward MACs: only generated when ENABLE_BACKWARD_G=true
gen_bwd_mac_guard: if ENABLE_BACKWARD_G generate
    gen_bwd_mac_units: for in_idx in 0 to INPUT_SIZE-1 generate
        bwd_mac_inst: entity work.quantized_mac ...
    end generate;
end generate;

-- Default signals when backward not generated
gen_no_bwd_mac: if not ENABLE_BACKWARD_G generate
    gen_bwd_defaults: for in_idx in 0 to INPUT_SIZE-1 generate
        grad_inputs(in_idx) <= (others => '0');
    end generate;
    bwd_mac_ready <= (others => '1');
end generate;

-- Weight gradient multipliers: only generated when ENABLE_BACKWARD_G=true
gen_grad_weight_guard: if ENABLE_BACKWARD_G generate
    gen_weight_gradients: process(grad_outputs, saved_input) ...
    end process;
end generate;

gen_no_grad_weight: if not ENABLE_BACKWARD_G generate
    -- Default zeros for all grad_weights
    ...
end generate;
```

Note: Vivado does not support VHDL-2008 `else generate` syntax. Separate `if not ENABLE_BACKWARD_G generate` blocks are used instead.

### Change 3: Fix output_valid Bug in Linear Layer

**File:** `linear_layer.vhd`

When ENABLE_BACKWARD_G=false, the OUTPUT_READY state immediately set `output_valid <= '0'` in the same cycle it was asserted, making it invisible to downstream logic. Fixed by removing the premature clear:

```vhdl
-- Before (broken): output_valid overridden to '0' same cycle
elsif not ENABLE_BACKWARD_G then
    state <= IDLE;
    output_valid <= '0';          -- REMOVED

-- After (fixed): output_valid stays '1' for 1 cycle before IDLE clears it
elsif not ENABLE_BACKWARD_G then
    state <= IDLE;
```

### Change 4: Clock Divider (100 MHz -> 50 MHz)

**File:** `arty_s7_ecg_wrapper.vhd`

Even after removing backward hardware, the forward path critical path needed ~13.5 ns, exceeding the 10 ns period at 100 MHz. Added a toggle flip-flop clock divider:

```vhdl
signal clk_div_reg : std_logic := '0';

process(CLK100MHZ)
begin
    if rising_edge(CLK100MHZ) then
        clk_div_reg <= not clk_div_reg;
    end if;
end process;

clk <= clk_div_reg;  -- 50 MHz to all CNN logic
```

Also updated the debounce counter from 2,000,000 to 1,000,000 (20 ms at 50 MHz).

### Change 5: Generated Clock Constraint in XDC

**File:** `vivado/arty_s7_ecg_classifier/constraints/arty_s7.xdc`

Without this constraint, Vivado did not recognize the divided clock as a clock domain. All 3,020 CNN registers were unconstrained (TIMING-17 warnings), and the reported WNS only covered the toggle flip-flop itself.

Added:
```tcl
create_generated_clock -name clk_50mhz -source [get_ports CLK100MHZ] -divide_by 2 [get_pins clk_div_reg_reg/Q]
```

This made Vivado properly constrain all CNN registers to the 20 ns (50 MHz) period.

### Change 6: Testbench Timeout Increase

**File:** `tb_arty_s7_ecg_wrapper.vhd`

Increased wait from 1,500 to 5,000 clock cycles. The 2-MAC inference takes approximately 3,773 cycles at 50 MHz effective clock.

---

## Files Modified (Summary)

| File | Change |
|------|--------|
| `cnn_training_system_real_inference.vhd` | ENABLE_BACKWARD_G => false (both layers) |
| `linear_layer.vhd` | Conditional generate for backward hardware + output_valid fix |
| `arty_s7_ecg_wrapper.vhd` | 100->50 MHz clock divider (toggle FF) + debounce adjustment |
| `constraints/arty_s7.xdc` | Added create_generated_clock for clk_50mhz |
| `tb_arty_s7_ecg_wrapper.vhd` | Timeout 1500->5000 cycles |
| `tests/run_cnn_training_real_inference.py` | waves=False (GHDL VPI bug workaround) |

---

## Verification

### Simulation (GHDL + cocotb)
- 3/3 inference tests pass (93.0% accuracy, max error 0.0637 vs PyTorch)
- VHDL testbench (tb_arty_s7_ecg_wrapper) passes — sample 0 classified as Normal

### On-Board (Arty S7)
- 4/4 samples classified correctly
- Timing met with +7.906 ns slack
- LED indicators working (busy, ready, classification result)

---

## Board Usage

1. Press **btn0** to reset
2. Turn **sw3 ON** (enables direct switch selection)
3. Set **sw(1:0)** to select sample (00=sample 0, 01=sample 1, 10=sample 2, 11=sample 3)
4. Press **btn1** to run inference
5. Read result:
   - **led0**: Classification (OFF=Normal, ON=Abnormal)
   - **led1**: Busy (ON during inference)
   - **led2**: Ready (ON when idle or result available)

Alternative: With sw3 OFF, use btn2 (previous) / btn3 (next) to cycle through samples.
