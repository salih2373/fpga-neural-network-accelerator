--------------------------------------------------------------------------------
-- ECG Classifier Pretrained Weights Package
--
-- Generated from PyTorch training on ECG5000 dataset
-- Architecture: Conv1d(1→8, k=5) → ReLU → Linear(8→1)
--
-- Fixed-point format: Q8.8
-- Total parameters: 49 (40 conv + 8 linear + 1 bias)
--
-- AUTO-GENERATED FILE - DO NOT EDIT MANUALLY
-- Date: 2025-01-26
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

package ecg_pretrained_weights_pkg is

    -- Configuration constants
    constant CONV_OUTPUT_CH : integer := 8;
    constant CONV_INPUT_CH  : integer := 1;
    constant KERNEL_SIZE    : integer := 5;
    constant LINEAR_INPUT   : integer := 8;
    constant LINEAR_OUTPUT  : integer := 1;
    constant WEIGHT_WIDTH   : integer := 16;
    constant FRAC_BITS      : integer := 8;

    -- Conv1D weights: 8 output channels × 1 input channel × 5 kernel
    -- Indexing: conv_weights(out_ch * 5 + k_pos)
    type conv_weight_array_t is array (0 to 39) of std_logic_vector(15 downto 0);
    constant PRETRAINED_CONV_WEIGHTS : conv_weight_array_t := (
        x"0021",  -- out_ch=0, k_pos=0, value=0.1300
        x"0023",  -- out_ch=0, k_pos=1, value=0.1376
        x"FFF3",  -- out_ch=0, k_pos=2, value=-0.0519
        x"0029",  -- out_ch=0, k_pos=3, value=0.1620
        x"FFFA",  -- out_ch=0, k_pos=4, value=-0.0252
        x"000C",  -- out_ch=1, k_pos=0, value=0.0468
        x"FFEE",  -- out_ch=1, k_pos=1, value=-0.0714
        x"001F",  -- out_ch=1, k_pos=2, value=0.1219
        x"002C",  -- out_ch=1, k_pos=3, value=0.1731
        x"FFD7",  -- out_ch=1, k_pos=4, value=-0.1582
        x"0026",  -- out_ch=2, k_pos=0, value=0.1478
        x"0003",  -- out_ch=2, k_pos=1, value=0.0126
        x"001D",  -- out_ch=2, k_pos=2, value=0.1144
        x"0003",  -- out_ch=2, k_pos=3, value=0.0106
        x"0019",  -- out_ch=2, k_pos=4, value=0.0979
        x"FFDC",  -- out_ch=3, k_pos=0, value=-0.1404
        x"FFEF",  -- out_ch=3, k_pos=1, value=-0.0673
        x"FFC2",  -- out_ch=3, k_pos=2, value=-0.2422
        x"FFAB",  -- out_ch=3, k_pos=3, value=-0.3329
        x"FFF3",  -- out_ch=3, k_pos=4, value=-0.0490
        x"FFC3",  -- out_ch=4, k_pos=0, value=-0.2369
        x"FFB7",  -- out_ch=4, k_pos=1, value=-0.2847
        x"FF96",  -- out_ch=4, k_pos=2, value=-0.4157
        x"FFCD",  -- out_ch=4, k_pos=3, value=-0.1975
        x"FFC1",  -- out_ch=4, k_pos=4, value=-0.2445
        x"FFF6",  -- out_ch=5, k_pos=0, value=-0.0394
        x"0007",  -- out_ch=5, k_pos=1, value=0.0274
        x"FFFD",  -- out_ch=5, k_pos=2, value=-0.0110
        x"001D",  -- out_ch=5, k_pos=3, value=0.1117
        x"FFD8",  -- out_ch=5, k_pos=4, value=-0.1581
        x"0024",  -- out_ch=6, k_pos=0, value=0.1417
        x"FFD1",  -- out_ch=6, k_pos=1, value=-0.1841
        x"001F",  -- out_ch=6, k_pos=2, value=0.1200
        x"0003",  -- out_ch=6, k_pos=3, value=0.0111
        x"FFFA",  -- out_ch=6, k_pos=4, value=-0.0221
        x"001C",  -- out_ch=7, k_pos=0, value=0.1075
        x"0005",  -- out_ch=7, k_pos=1, value=0.0199
        x"0024",  -- out_ch=7, k_pos=2, value=0.1413
        x"0004",  -- out_ch=7, k_pos=3, value=0.0161
        x"FFF4"  -- out_ch=7, k_pos=4, value=-0.0487
    );

    -- Linear weights: 1 output × 8 inputs
    type linear_weight_array_t is array (0 to 7) of std_logic_vector(15 downto 0);
    constant PRETRAINED_LINEAR_WEIGHTS : linear_weight_array_t := (
        x"000F",  -- input 0, value=0.0589
        x"FFD8",  -- input 1, value=-0.1575
        x"0025",  -- input 2, value=0.1462
        x"008C",  -- input 3, value=0.5459
        x"00A5",  -- input 4, value=0.6448
        x"FFDF",  -- input 5, value=-0.1307
        x"0039",  -- input 6, value=0.2213
        x"0008"  -- input 7, value=0.0296
    );

    -- Linear bias
    constant PRETRAINED_LINEAR_BIAS : std_logic_vector(15 downto 0) := x"0041";  -- value=0.2524

end package ecg_pretrained_weights_pkg;
