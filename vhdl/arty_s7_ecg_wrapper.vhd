--------------------------------------------------------------------------------
-- Arty S7 ECG Classification Wrapper
--
-- Top-level wrapper for deploying CNN inference on Arty S7 FPGA board.
-- Demonstrates real-time ECG classification with pretrained weights.
--
-- Architecture:
--   Conv1D(1→8, k=5) → ReLU → Linear(8→1) → Classification
--
-- Features:
--   - Pretrained weights loaded from package at power-on
--   - 4 hardcoded test ECG samples in Block RAM
--   - Button-driven inference (press button → see result on LEDs)
--   - Parameterized NUM_MAC_UNITS for resource/performance trade-off study
--
-- Hardware Interface (Arty S7):
--   - btn(0): Reset system
--   - btn(1): Start inference on selected sample
--   - btn(2): Previous sample (decrement sample selector)
--   - btn(3): Next sample (increment sample selector)
--   - sw(1:0): Direct sample selection (0-3)
--   - led(0): Classification result (0=Normal, 1=Abnormal)
--   - led(1): Busy indicator (inference in progress)
--   - led(2): Ready indicator (idle/result available)
--   - led(3): Error indicator (reserved)
--
-- Usage:
--   1. Press btn(0) to reset (loads pretrained weights)
--   2. Use sw(1:0) or btn(2)/btn(3) to select sample (0-3)
--   3. Press btn(1) to run inference
--   4. Watch led(1) go high (busy), then led(2) (done)
--   5. Read result on led(0): 0=Normal ECG, 1=Abnormal ECG
--
-- Note: Sample ROM contains placeholder data. Replace with real ECG5000 samples
--       by modifying the init_sample_rom process.
--
-- Author: Salih (Master's Thesis)
-- Date: 2026-02-05
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;  -- For clog2
use work.ecg_pretrained_weights_pkg.all;  -- Pretrained weights

entity arty_s7_ecg_wrapper is
    generic(
        -- CNN configuration (must match pretrained weights)
        NUM_MAC_UNITS : integer := 2;  -- Configurable: 1, 2, 4, 8
        DATA_WIDTH    : integer := 16; -- Q8.8 format
        FRAC_BITS     : integer := 8   -- 8 fractional bits
    );
    port(
        -- Arty S7 board I/O
        CLK100MHZ : in  std_logic;                     -- 100MHz clock input
        btn       : in  std_logic_vector(3 downto 0);  -- 4 buttons
        sw        : in  std_logic_vector(3 downto 0);  -- 4 switches
        led       : out std_logic_vector(3 downto 0)   -- 4 LEDs
    );
end entity;

architecture rtl of arty_s7_ecg_wrapper is

    -- ========================================================================
    -- SYNTHESIS ATTRIBUTES - Prevent logic optimization
    -- ========================================================================

    -- Prevent Vivado from optimizing away CNN logic
    attribute DONT_TOUCH : string;
    attribute KEEP : string;

    -- ========================================================================
    -- COMPONENT DECLARATIONS
    -- ========================================================================

    component cnn_training_system_real_inference is
        generic(
            INPUT_LENGTH      : integer := 64;
            INPUT_CHANNELS    : integer := 1;
            CONV_OUTPUT_CH    : integer := 8;
            KERNEL_SIZE       : integer := 5;
            NUM_MAC_UNITS     : integer := 2;
            LINEAR_OUTPUT     : integer := 1;
            DATA_WIDTH        : integer := 16;
            WEIGHT_WIDTH      : integer := 16;
            GRAD_WIDTH        : integer := 16;
            LOSS_WIDTH        : integer := 32;
            ACCUM_WIDTH       : integer := 32;
            FRAC_BITS         : integer := 8;
            LOSS_FRAC_BITS    : integer := 8;
            LR_FRAC_BITS      : integer := 8;
            LEARNING_RATE     : integer := 1
        );
        port(
            clk : in std_logic;
            rst : in std_logic;
            inference_mode        : in  std_logic;
            train_sample          : in  std_logic_vector(INPUT_CHANNELS*DATA_WIDTH-1 downto 0);
            train_sample_valid    : in  std_logic;
            train_target          : in  std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
            train_start           : in  std_logic;
            train_ready           : out std_logic;
            train_loss            : out std_logic_vector(LOSS_WIDTH-1 downto 0);
            train_loss_valid      : out std_logic;
            train_prediction      : out std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
            train_done            : out std_logic;
            conv_kernel_we        : in  std_logic;
            conv_kernel_data      : in  std_logic_vector(WEIGHT_WIDTH-1 downto 0);
            conv_output_ch_addr   : in  std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
            conv_input_ch_addr    : in  std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0);
            conv_kernel_pos_addr  : in  std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0);
            linear_weight_we      : in  std_logic;
            linear_weight_data    : in  std_logic_vector(WEIGHT_WIDTH-1 downto 0);
            linear_weight_out_addr: in  std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);
            linear_weight_in_addr : in  std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
            linear_bias_we        : in  std_logic;
            linear_bias_data      : in  std_logic_vector(WEIGHT_WIDTH-1 downto 0);
            linear_bias_out_addr  : in  std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);
            debug_state           : out std_logic_vector(3 downto 0);
            debug_conv_valid      : out std_logic;
            debug_linear_valid    : out std_logic;
            debug_conv_output_count : out std_logic_vector(7 downto 0);
            debug_sample_counter    : out std_logic_vector(7 downto 0);
            debug_conv_out_ch0      : out std_logic_vector(DATA_WIDTH-1 downto 0);
            debug_relu_out_ch0      : out std_logic_vector(DATA_WIDTH-1 downto 0);
            debug_linear_in_ch0     : out std_logic_vector(DATA_WIDTH-1 downto 0)
        );
    end component;

    -- ========================================================================
    -- TYPE DECLARATIONS
    -- ========================================================================

    -- FSM states
    type state_t is (
        RESET_STATE,           -- Power-on initialization
        LOAD_WEIGHTS_CONV,     -- Load conv weights from package
        LOAD_WEIGHTS_LINEAR,   -- Load linear weights from package
        LOAD_BIAS,             -- Load linear bias from package
        IDLE,                  -- Wait for user input
        SEND_SAMPLES,          -- Stream 64 samples to CNN
        START_INFERENCE,       -- Trigger inference
        WAIT_DONE,             -- Wait for inference completion
        DISPLAY_RESULT         -- Display result, wait for next inference
    );
    signal state : state_t := RESET_STATE;

    -- Sample ROM: Store 4 test ECG samples (64 samples each, Q8.8 format)
    type sample_t is array(0 to 63) of signed(DATA_WIDTH-1 downto 0);
    type sample_rom_t is array(0 to 3) of sample_t;
    signal sample_rom : sample_rom_t;

    -- ========================================================================
    -- SIGNAL DECLARATIONS
    -- ========================================================================

    -- Clock and reset
    signal clk : std_logic;
    signal clk_div_reg : std_logic := '0';  -- Toggle FF for 100→50 MHz division
    signal rst_meta, rst_sync : std_logic := '1';  -- Reset synchronizer

    -- Button edge detection
    signal btn_sync, btn_prev : std_logic_vector(3 downto 0) := (others => '0');
    signal btn_rising : std_logic_vector(3 downto 0);

    -- Sample selection
    signal sample_selector : unsigned(1 downto 0) := (others => '0');
    signal current_sample : sample_t;

    -- FSM counters
    signal weight_counter : integer range 0 to 255 := 0;
    signal sample_counter : integer range 0 to 64 := 0;  -- Must hold 64 to trigger WAIT_DONE transition
    signal wait_counter : integer range 0 to 1000000 := 0;  -- 20 ms @ 50 MHz

    -- CNN interface signals
    signal cnn_rst : std_logic := '0';
    signal cnn_inference_mode : std_logic := '1';  -- Always inference mode
    signal cnn_sample : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal cnn_sample_valid : std_logic := '0';
    signal cnn_target : std_logic_vector(DATA_WIDTH-1 downto 0) := (others => '0');
    signal cnn_start : std_logic := '0';
    signal cnn_ready : std_logic;
    signal cnn_prediction : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal cnn_done : std_logic;

    -- Weight loading signals
    signal conv_we : std_logic := '0';
    signal conv_data : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal conv_out_ch_addr : std_logic_vector(clog2(8)-1 downto 0);
    signal conv_in_ch_addr : std_logic_vector(clog2(1)-1 downto 0);
    signal conv_k_pos_addr : std_logic_vector(clog2(5)-1 downto 0);
    signal linear_we : std_logic := '0';
    signal linear_data : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal linear_out_addr : std_logic_vector(clog2(1)-1 downto 0);
    signal linear_in_addr : std_logic_vector(clog2(8)-1 downto 0);
    signal bias_we : std_logic := '0';
    signal bias_data : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal bias_out_addr : std_logic_vector(clog2(1)-1 downto 0);

    -- Classification result
    signal prediction_latched : signed(DATA_WIDTH-1 downto 0) := (others => '0');
    signal classification : std_logic := '0';  -- 0=Normal, 1=Abnormal

    -- Debug signals (unused, but required by component)
    signal debug_state : std_logic_vector(3 downto 0);
    signal debug_conv_valid, debug_linear_valid : std_logic;
    signal debug_conv_output_count, debug_sample_counter : std_logic_vector(7 downto 0);
    signal debug_conv_out_ch0, debug_relu_out_ch0, debug_linear_in_ch0 : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal train_loss : std_logic_vector(31 downto 0);
    signal train_loss_valid : std_logic;

    -- ========================================================================
    -- SYNTHESIS ATTRIBUTE SPECIFICATIONS
    -- ========================================================================
    -- Apply DONT_TOUCH to CNN instance to prevent optimization
    attribute DONT_TOUCH of cnn_inst : label is "TRUE";

    -- Apply KEEP to critical signals to preserve data path
    attribute KEEP of cnn_sample : signal is "TRUE";
    attribute KEEP of cnn_prediction : signal is "TRUE";
    attribute KEEP of cnn_done : signal is "TRUE";

begin

    -- ========================================================================
    -- CLOCK DIVIDER: 100 MHz → 50 MHz
    -- ========================================================================
    -- Critical path needs 13.5 ns (WNS = -3.5 ns at 100 MHz).
    -- 50 MHz gives 20 ns period = 6.5 ns positive slack.
    -- Inference time doubles (~75 µs) but still instant for button press.

    -- Toggle flip-flop: divides 100 MHz by 2
    -- Vivado will automatically infer a BUFG for this signal
    process(CLK100MHZ)
    begin
        if rising_edge(CLK100MHZ) then
            clk_div_reg <= not clk_div_reg;
        end if;
    end process;

    clk <= clk_div_reg;

    -- ========================================================================
    -- RESET SYNCHRONIZER
    -- ========================================================================

    -- Double-flop synchronizer for reset button (btn(0))
    process(clk)
    begin
        if rising_edge(clk) then
            rst_meta <= btn(0);
            rst_sync <= rst_meta;
        end if;
    end process;

    -- ========================================================================
    -- BUTTON EDGE DETECTION
    -- ========================================================================

    process(clk)
    begin
        if rising_edge(clk) then
            btn_sync <= btn;
            btn_prev <= btn_sync;
            for i in 0 to 3 loop
                btn_rising(i) <= btn_sync(i) and not btn_prev(i);
            end loop;
        end if;
    end process;

    -- ========================================================================
    -- SAMPLE SELECTION
    -- ========================================================================

    process(clk)
    begin
        if rising_edge(clk) then
            if rst_sync = '1' then
                sample_selector <= (others => '0');
            else
                -- Direct selection from switches
                if sw(3) = '1' then
                    sample_selector <= unsigned(sw(1 downto 0));
                -- Button control: btn(2)=previous, btn(3)=next
                elsif btn_rising(2) = '1' then
                    sample_selector <= sample_selector - 1;
                elsif btn_rising(3) = '1' then
                    sample_selector <= sample_selector + 1;
                end if;
            end if;
        end if;
    end process;

    -- Select current sample from ROM
    current_sample <= sample_rom(to_integer(sample_selector));

    -- ========================================================================
    -- SAMPLE ROM INITIALIZATION
    -- ========================================================================
    -- TODO: Replace with real ECG5000 test samples
    -- This is placeholder data for demonstration purposes

    process(clk)
    begin
        if rising_edge(clk) then
            if rst_sync = '1' then
                -- Real ECG5000 test samples (Q8.8 fixed-point format)
                -- Generated by: vivado/arty_s7_ecg_classifier/scripts/generate_sample_rom.py

                -- Sample 0: Normal ECG (original index: 0)
                -- Expected classification: 0
                -- Sample statistics: min=-0.565, max=0.427, mean=-0.043
                sample_rom(0)(0) <= x"006D";  -- 0.4273
                sample_rom(0)(1) <= x"FFA2";  -- -0.3654
                sample_rom(0)(2) <= x"FF6F";  -- -0.5654
                sample_rom(0)(3) <= x"FFC6";  -- -0.2248
                sample_rom(0)(4) <= x"FFFA";  -- -0.0217
                sample_rom(0)(5) <= x"0010";  -- 0.0630
                sample_rom(0)(6) <= x"000E";  -- 0.0562
                sample_rom(0)(7) <= x"000C";  -- 0.0480
                sample_rom(0)(8) <= x"000A";  -- 0.0393
                sample_rom(0)(9) <= x"0009";  -- 0.0335
                sample_rom(0)(10) <= x"0002";  -- 0.0087
                sample_rom(0)(11) <= x"FFFB";  -- -0.0211
                sample_rom(0)(12) <= x"FFF6";  -- -0.0380
                sample_rom(0)(13) <= x"FFF0";  -- -0.0616
                sample_rom(0)(14) <= x"FFE9";  -- -0.0902
                sample_rom(0)(15) <= x"FFE4";  -- -0.1088
                sample_rom(0)(16) <= x"FFE2";  -- -0.1169
                sample_rom(0)(17) <= x"FFE1";  -- -0.1196
                sample_rom(0)(18) <= x"FFE5";  -- -0.1053
                sample_rom(0)(19) <= x"FFEB";  -- -0.0825
                sample_rom(0)(20) <= x"FFF3";  -- -0.0497
                sample_rom(0)(21) <= x"FFFB";  -- -0.0187
                sample_rom(0)(22) <= x"FFFD";  -- -0.0135
                sample_rom(0)(23) <= x"0000";  -- -0.0008
                sample_rom(0)(24) <= x"0002";  -- 0.0094
                sample_rom(0)(25) <= x"0002";  -- 0.0076
                sample_rom(0)(26) <= x"0000";  -- -0.0007
                sample_rom(0)(27) <= x"0000";  -- 0.0002
                sample_rom(0)(28) <= x"0001";  -- 0.0046
                sample_rom(0)(29) <= x"0006";  -- 0.0223
                sample_rom(0)(30) <= x"0009";  -- 0.0345
                sample_rom(0)(31) <= x"0008";  -- 0.0321
                sample_rom(0)(32) <= x"0008";  -- 0.0330
                sample_rom(0)(33) <= x"0009";  -- 0.0364
                sample_rom(0)(34) <= x"0008";  -- 0.0325
                sample_rom(0)(35) <= x"0003";  -- 0.0117
                sample_rom(0)(36) <= x"0001";  -- 0.0045
                sample_rom(0)(37) <= x"FFFF";  -- -0.0046
                sample_rom(0)(38) <= x"FFFD";  -- -0.0136
                sample_rom(0)(39) <= x"FFFB";  -- -0.0201
                sample_rom(0)(40) <= x"FFF3";  -- -0.0490
                sample_rom(0)(41) <= x"FFF0";  -- -0.0618
                sample_rom(0)(42) <= x"FFF0";  -- -0.0617
                sample_rom(0)(43) <= x"FFF4";  -- -0.0474
                sample_rom(0)(44) <= x"FFF7";  -- -0.0349
                sample_rom(0)(45) <= x"000B";  -- 0.0429
                sample_rom(0)(46) <= x"0017";  -- 0.0912
                sample_rom(0)(47) <= x"002A";  -- 0.1650
                sample_rom(0)(48) <= x"0021";  -- 0.1289
                sample_rom(0)(49) <= x"000B";  -- 0.0446
                sample_rom(0)(50) <= x"FFF6";  -- -0.0381
                sample_rom(0)(51) <= x"FFD9";  -- -0.1505
                sample_rom(0)(52) <= x"FFCF";  -- -0.1925
                sample_rom(0)(53) <= x"FFD2";  -- -0.1816
                sample_rom(0)(54) <= x"FFCD";  -- -0.2011
                sample_rom(0)(55) <= x"FFCB";  -- -0.2057
                sample_rom(0)(56) <= x"FFCB";  -- -0.2080
                sample_rom(0)(57) <= x"FFCA";  -- -0.2094
                sample_rom(0)(58) <= x"FFCF";  -- -0.1927
                sample_rom(0)(59) <= x"FFF4";  -- -0.0457
                sample_rom(0)(60) <= x"FFFF";  -- -0.0046
                sample_rom(0)(61) <= x"0009";  -- 0.0334
                sample_rom(0)(62) <= x"0014";  -- 0.0794
                sample_rom(0)(63) <= x"FFB7";  -- -0.2855

                -- Sample 1: Normal ECG (original index: 1)
                -- Expected classification: 0
                -- Sample statistics: min=-0.582, max=0.202, mean=-0.045
                sample_rom(1)(0) <= x"FFC9";  -- -0.2146
                sample_rom(1)(1) <= x"FF6B";  -- -0.5819
                sample_rom(1)(2) <= x"FF94";  -- -0.4202
                sample_rom(1)(3) <= x"FFC0";  -- -0.2516
                sample_rom(1)(4) <= x"FFE6";  -- -0.1020
                sample_rom(1)(5) <= x"FFE7";  -- -0.0970
                sample_rom(1)(6) <= x"FFE9";  -- -0.0896
                sample_rom(1)(7) <= x"FFE7";  -- -0.0963
                sample_rom(1)(8) <= x"FFE7";  -- -0.0991
                sample_rom(1)(9) <= x"FFE6";  -- -0.1016
                sample_rom(1)(10) <= x"FFE4";  -- -0.1104
                sample_rom(1)(11) <= x"FFE2";  -- -0.1187
                sample_rom(1)(12) <= x"FFE0";  -- -0.1236
                sample_rom(1)(13) <= x"FFDE";  -- -0.1333
                sample_rom(1)(14) <= x"FFDD";  -- -0.1358
                sample_rom(1)(15) <= x"FFDB";  -- -0.1462
                sample_rom(1)(16) <= x"FFDB";  -- -0.1437
                sample_rom(1)(17) <= x"FFDF";  -- -0.1293
                sample_rom(1)(18) <= x"FFE2";  -- -0.1176
                sample_rom(1)(19) <= x"FFE8";  -- -0.0953
                sample_rom(1)(20) <= x"FFEF";  -- -0.0680
                sample_rom(1)(21) <= x"FFF2";  -- -0.0540
                sample_rom(1)(22) <= x"FFF4";  -- -0.0452
                sample_rom(1)(23) <= x"FFF3";  -- -0.0491
                sample_rom(1)(24) <= x"FFF9";  -- -0.0258
                sample_rom(1)(25) <= x"FFF9";  -- -0.0270
                sample_rom(1)(26) <= x"FFF9";  -- -0.0289
                sample_rom(1)(27) <= x"FFFB";  -- -0.0192
                sample_rom(1)(28) <= x"FFFE";  -- -0.0076
                sample_rom(1)(29) <= x"FFFF";  -- -0.0051
                sample_rom(1)(30) <= x"0003";  -- 0.0122
                sample_rom(1)(31) <= x"0005";  -- 0.0184
                sample_rom(1)(32) <= x"0009";  -- 0.0340
                sample_rom(1)(33) <= x"0009";  -- 0.0353
                sample_rom(1)(34) <= x"0005";  -- 0.0214
                sample_rom(1)(35) <= x"0006";  -- 0.0237
                sample_rom(1)(36) <= x"0006";  -- 0.0219
                sample_rom(1)(37) <= x"0002";  -- 0.0070
                sample_rom(1)(38) <= x"0000";  -- -0.0014
                sample_rom(1)(39) <= x"0000";  -- 0.0004
                sample_rom(1)(40) <= x"FFFF";  -- -0.0031
                sample_rom(1)(41) <= x"0000";  -- -0.0001
                sample_rom(1)(42) <= x"0001";  -- 0.0044
                sample_rom(1)(43) <= x"0001";  -- 0.0022
                sample_rom(1)(44) <= x"0003";  -- 0.0134
                sample_rom(1)(45) <= x"0011";  -- 0.0671
                sample_rom(1)(46) <= x"001D";  -- 0.1145
                sample_rom(1)(47) <= x"002B";  -- 0.1696
                sample_rom(1)(48) <= x"0034";  -- 0.2020
                sample_rom(1)(49) <= x"002C";  -- 0.1723
                sample_rom(1)(50) <= x"001C";  -- 0.1087
                sample_rom(1)(51) <= x"0000";  -- 0.0016
                sample_rom(1)(52) <= x"FFF2";  -- -0.0528
                sample_rom(1)(53) <= x"FFF1";  -- -0.0597
                sample_rom(1)(54) <= x"FFF2";  -- -0.0543
                sample_rom(1)(55) <= x"FFF3";  -- -0.0520
                sample_rom(1)(56) <= x"FFF0";  -- -0.0615
                sample_rom(1)(57) <= x"FFF3";  -- -0.0514
                sample_rom(1)(58) <= x"FFF8";  -- -0.0295
                sample_rom(1)(59) <= x"0017";  -- 0.0907
                sample_rom(1)(60) <= x"0028";  -- 0.1578
                sample_rom(1)(61) <= x"000F";  -- 0.0584
                sample_rom(1)(62) <= x"FFFD";  -- -0.0125
                sample_rom(1)(63) <= x"FFCF";  -- -0.1911

                -- Sample 2: Abnormal ECG (original index: 2627)
                -- Expected classification: 1
                -- Sample statistics: min=-0.522, max=0.041, mean=-0.042
                sample_rom(2)(0) <= x"FFE3";  -- -0.1120
                sample_rom(2)(1) <= x"FFCA";  -- -0.2126
                sample_rom(2)(2) <= x"FFB5";  -- -0.2930
                sample_rom(2)(3) <= x"FFB2";  -- -0.3051
                sample_rom(2)(4) <= x"FFBE";  -- -0.2574
                sample_rom(2)(5) <= x"FFD7";  -- -0.1605
                sample_rom(2)(6) <= x"FFE8";  -- -0.0933
                sample_rom(2)(7) <= x"FFF5";  -- -0.0442
                sample_rom(2)(8) <= x"FFFD";  -- -0.0100
                sample_rom(2)(9) <= x"0001";  -- 0.0047
                sample_rom(2)(10) <= x"0000";  -- -0.0016
                sample_rom(2)(11) <= x"0002";  -- 0.0064
                sample_rom(2)(12) <= x"0001";  -- 0.0047
                sample_rom(2)(13) <= x"0002";  -- 0.0077
                sample_rom(2)(14) <= x"0003";  -- 0.0100
                sample_rom(2)(15) <= x"0002";  -- 0.0071
                sample_rom(2)(16) <= x"0001";  -- 0.0048
                sample_rom(2)(17) <= x"0001";  -- 0.0050
                sample_rom(2)(18) <= x"0000";  -- 0.0013
                sample_rom(2)(19) <= x"0001";  -- 0.0025
                sample_rom(2)(20) <= x"0000";  -- 0.0017
                sample_rom(2)(21) <= x"0001";  -- 0.0054
                sample_rom(2)(22) <= x"FFFF";  -- -0.0024
                sample_rom(2)(23) <= x"FFFF";  -- -0.0034
                sample_rom(2)(24) <= x"0000";  -- -0.0002
                sample_rom(2)(25) <= x"0001";  -- 0.0049
                sample_rom(2)(26) <= x"0000";  -- -0.0009
                sample_rom(2)(27) <= x"0003";  -- 0.0119
                sample_rom(2)(28) <= x"0001";  -- 0.0024
                sample_rom(2)(29) <= x"0002";  -- 0.0076
                sample_rom(2)(30) <= x"0000";  -- 0.0007
                sample_rom(2)(31) <= x"0003";  -- 0.0121
                sample_rom(2)(32) <= x"0004";  -- 0.0154
                sample_rom(2)(33) <= x"0006";  -- 0.0240
                sample_rom(2)(34) <= x"0007";  -- 0.0256
                sample_rom(2)(35) <= x"0007";  -- 0.0275
                sample_rom(2)(36) <= x"0009";  -- 0.0371
                sample_rom(2)(37) <= x"000B";  -- 0.0412
                sample_rom(2)(38) <= x"000B";  -- 0.0414
                sample_rom(2)(39) <= x"000A";  -- 0.0407
                sample_rom(2)(40) <= x"0009";  -- 0.0363
                sample_rom(2)(41) <= x"000A";  -- 0.0384
                sample_rom(2)(42) <= x"0009";  -- 0.0361
                sample_rom(2)(43) <= x"0009";  -- 0.0371
                sample_rom(2)(44) <= x"000A";  -- 0.0382
                sample_rom(2)(45) <= x"0009";  -- 0.0340
                sample_rom(2)(46) <= x"000A";  -- 0.0379
                sample_rom(2)(47) <= x"0007";  -- 0.0260
                sample_rom(2)(48) <= x"0009";  -- 0.0349
                sample_rom(2)(49) <= x"0009";  -- 0.0337
                sample_rom(2)(50) <= x"0009";  -- 0.0350
                sample_rom(2)(51) <= x"0005";  -- 0.0200
                sample_rom(2)(52) <= x"0006";  -- 0.0233
                sample_rom(2)(53) <= x"0009";  -- 0.0344
                sample_rom(2)(54) <= x"0004";  -- 0.0168
                sample_rom(2)(55) <= x"FFFA";  -- -0.0234
                sample_rom(2)(56) <= x"FFF4";  -- -0.0476
                sample_rom(2)(57) <= x"FFED";  -- -0.0757
                sample_rom(2)(58) <= x"FFD9";  -- -0.1529
                sample_rom(2)(59) <= x"FFB0";  -- -0.3138
                sample_rom(2)(60) <= x"FF87";  -- -0.4735
                sample_rom(2)(61) <= x"FF7A";  -- -0.5225
                sample_rom(2)(62) <= x"FFB0";  -- -0.3118
                sample_rom(2)(63) <= x"FFE5";  -- -0.1042

                -- Sample 3: Abnormal ECG (original index: 2628)
                -- Expected classification: 1
                -- Sample statistics: min=-0.530, max=0.042, mean=-0.042
                sample_rom(3)(0) <= x"FFD2";  -- -0.1807
                sample_rom(3)(1) <= x"FFC4";  -- -0.2333
                sample_rom(3)(2) <= x"FFB1";  -- -0.3090
                sample_rom(3)(3) <= x"FFB5";  -- -0.2933
                sample_rom(3)(4) <= x"FFCB";  -- -0.2082
                sample_rom(3)(5) <= x"FFE7";  -- -0.0962
                sample_rom(3)(6) <= x"FFED";  -- -0.0761
                sample_rom(3)(7) <= x"FFFC";  -- -0.0161
                sample_rom(3)(8) <= x"FFFE";  -- -0.0069
                sample_rom(3)(9) <= x"0002";  -- 0.0059
                sample_rom(3)(10) <= x"0001";  -- 0.0039
                sample_rom(3)(11) <= x"0004";  -- 0.0172
                sample_rom(3)(12) <= x"0004";  -- 0.0171
                sample_rom(3)(13) <= x"0003";  -- 0.0103
                sample_rom(3)(14) <= x"0002";  -- 0.0096
                sample_rom(3)(15) <= x"0001";  -- 0.0054
                sample_rom(3)(16) <= x"0001";  -- 0.0058
                sample_rom(3)(17) <= x"0002";  -- 0.0092
                sample_rom(3)(18) <= x"0003";  -- 0.0112
                sample_rom(3)(19) <= x"0005";  -- 0.0191
                sample_rom(3)(20) <= x"0005";  -- 0.0193
                sample_rom(3)(21) <= x"0003";  -- 0.0134
                sample_rom(3)(22) <= x"0003";  -- 0.0129
                sample_rom(3)(23) <= x"0002";  -- 0.0063
                sample_rom(3)(24) <= x"0003";  -- 0.0115
                sample_rom(3)(25) <= x"0002";  -- 0.0083
                sample_rom(3)(26) <= x"0002";  -- 0.0084
                sample_rom(3)(27) <= x"0002";  -- 0.0080
                sample_rom(3)(28) <= x"0002";  -- 0.0085
                sample_rom(3)(29) <= x"0001";  -- 0.0043
                sample_rom(3)(30) <= x"0001";  -- 0.0023
                sample_rom(3)(31) <= x"0003";  -- 0.0103
                sample_rom(3)(32) <= x"0004";  -- 0.0159
                sample_rom(3)(33) <= x"0007";  -- 0.0263
                sample_rom(3)(34) <= x"0007";  -- 0.0263
                sample_rom(3)(35) <= x"0006";  -- 0.0226
                sample_rom(3)(36) <= x"0007";  -- 0.0257
                sample_rom(3)(37) <= x"0009";  -- 0.0348
                sample_rom(3)(38) <= x"000A";  -- 0.0383
                sample_rom(3)(39) <= x"000B";  -- 0.0419
                sample_rom(3)(40) <= x"0006";  -- 0.0250
                sample_rom(3)(41) <= x"0009";  -- 0.0337
                sample_rom(3)(42) <= x"0007";  -- 0.0263
                sample_rom(3)(43) <= x"0007";  -- 0.0293
                sample_rom(3)(44) <= x"0009";  -- 0.0353
                sample_rom(3)(45) <= x"0008";  -- 0.0329
                sample_rom(3)(46) <= x"0009";  -- 0.0346
                sample_rom(3)(47) <= x"0006";  -- 0.0235
                sample_rom(3)(48) <= x"0009";  -- 0.0335
                sample_rom(3)(49) <= x"0009";  -- 0.0343
                sample_rom(3)(50) <= x"0006";  -- 0.0233
                sample_rom(3)(51) <= x"0001";  -- 0.0030
                sample_rom(3)(52) <= x"0001";  -- 0.0054
                sample_rom(3)(53) <= x"0008";  -- 0.0299
                sample_rom(3)(54) <= x"FFFF";  -- -0.0022
                sample_rom(3)(55) <= x"FFF6";  -- -0.0404
                sample_rom(3)(56) <= x"FFEB";  -- -0.0833
                sample_rom(3)(57) <= x"FFE9";  -- -0.0900
                sample_rom(3)(58) <= x"FFD9";  -- -0.1532
                sample_rom(3)(59) <= x"FFB3";  -- -0.3006
                sample_rom(3)(60) <= x"FF8A";  -- -0.4623
                sample_rom(3)(61) <= x"FF78";  -- -0.5302
                sample_rom(3)(62) <= x"FFA5";  -- -0.3546
                sample_rom(3)(63) <= x"FFE4";  -- -0.1075
            end if;
        end if;
    end process;

    -- ========================================================================
    -- MAIN FSM
    -- ========================================================================

    process(clk)
        variable out_ch : integer;
        variable in_ch : integer;
        variable k_pos : integer;
    begin
        if rising_edge(clk) then
            if rst_sync = '1' then
                state <= RESET_STATE;
                weight_counter <= 0;
                sample_counter <= 0;
                wait_counter <= 0;
                conv_we <= '0';
                linear_we <= '0';
                bias_we <= '0';
                cnn_sample_valid <= '0';
                cnn_start <= '0';
                cnn_rst <= '1';  -- Hold CNN in reset

            else
                -- Default: deassert single-cycle signals
                conv_we <= '0';
                linear_we <= '0';
                bias_we <= '0';
                cnn_sample_valid <= '0';
                cnn_start <= '0';

                case state is

                    -- ============================================================
                    -- RESET_STATE: Release CNN from reset, start weight loading
                    -- ============================================================
                    when RESET_STATE =>
                        cnn_rst <= '0';  -- Release CNN reset
                        weight_counter <= 0;
                        state <= LOAD_WEIGHTS_CONV;

                    -- ============================================================
                    -- LOAD_WEIGHTS_CONV: Load 40 conv weights from package
                    -- ============================================================
                    when LOAD_WEIGHTS_CONV =>
                        if weight_counter < 40 then
                            -- Decode flat index to 3D address
                            out_ch := weight_counter / 5;
                            k_pos := weight_counter mod 5;
                            in_ch := 0;  -- Only 1 input channel

                            conv_out_ch_addr <= std_logic_vector(to_unsigned(out_ch, clog2(8)));
                            conv_in_ch_addr <= std_logic_vector(to_unsigned(in_ch, clog2(1)));
                            conv_k_pos_addr <= std_logic_vector(to_unsigned(k_pos, clog2(5)));
                            conv_data <= PRETRAINED_CONV_WEIGHTS(weight_counter);
                            conv_we <= '1';

                            weight_counter <= weight_counter + 1;
                        else
                            weight_counter <= 0;
                            state <= LOAD_WEIGHTS_LINEAR;
                        end if;

                    -- ============================================================
                    -- LOAD_WEIGHTS_LINEAR: Load 8 linear weights from package
                    -- ============================================================
                    when LOAD_WEIGHTS_LINEAR =>
                        if weight_counter < 8 then
                            linear_out_addr <= std_logic_vector(to_unsigned(0, clog2(1)));  -- Output 0
                            linear_in_addr <= std_logic_vector(to_unsigned(weight_counter, clog2(8)));
                            linear_data <= PRETRAINED_LINEAR_WEIGHTS(weight_counter);
                            linear_we <= '1';

                            weight_counter <= weight_counter + 1;
                        else
                            weight_counter <= 0;
                            state <= LOAD_BIAS;
                        end if;

                    -- ============================================================
                    -- LOAD_BIAS: Load 1 linear bias from package
                    -- ============================================================
                    when LOAD_BIAS =>
                        bias_out_addr <= std_logic_vector(to_unsigned(0, clog2(1)));
                        bias_data <= PRETRAINED_LINEAR_BIAS;
                        bias_we <= '1';
                        state <= IDLE;

                    -- ============================================================
                    -- IDLE: Wait for user to press start button (btn(1))
                    -- ============================================================
                    when IDLE =>
                        if btn_rising(1) = '1' then
                            sample_counter <= 0;
                            state <= START_INFERENCE;  -- Assert start BEFORE sending samples
                        end if;

                    -- ============================================================
                    -- START_INFERENCE: Assert train_start for 1 cycle to move CNN
                    -- from IDLE → FORWARD_CONV, then wait 5 cycles (matching
                    -- cocotb test protocol) before streaming samples
                    -- ============================================================
                    when START_INFERENCE =>
                        cnn_start <= '1';
                        sample_counter <= 0;
                        wait_counter <= 0;
                        state <= SEND_SAMPLES;

                    -- ============================================================
                    -- SEND_SAMPLES: Wait 5 cycles then stream 64 samples to CNN
                    -- Matches cocotb test: 5 cycles after train_start before data
                    -- ============================================================
                    when SEND_SAMPLES =>
                        if wait_counter < 5 then
                            -- Wait for CNN to settle in FORWARD_CONV state
                            wait_counter <= wait_counter + 1;
                        elsif sample_counter < 64 then
                            cnn_sample <= std_logic_vector(current_sample(sample_counter));
                            cnn_sample_valid <= '1';
                            sample_counter <= sample_counter + 1;
                        else
                            sample_counter <= 0;
                            state <= WAIT_DONE;
                        end if;

                    -- ============================================================
                    -- WAIT_DONE: Wait for CNN to complete inference
                    -- ============================================================
                    when WAIT_DONE =>
                        if cnn_done = '1' then
                            prediction_latched <= signed(cnn_prediction);
                            wait_counter <= 0;  -- Reset for debounce timer
                            state <= DISPLAY_RESULT;
                        end if;

                    -- ============================================================
                    -- DISPLAY_RESULT: Display classification, wait for next
                    -- ============================================================
                    when DISPLAY_RESULT =>
                        -- Apply threshold for binary classification
                        -- Threshold = 0.5 in Q8.8 = 128
                        if prediction_latched >= to_signed(128, DATA_WIDTH) then
                            classification <= '1';  -- Abnormal ECG
                        else
                            classification <= '0';  -- Normal ECG
                        end if;

                        -- Debounce: wait 20 ms (1,000,000 cycles at 50 MHz)
                        -- before accepting next button press.
                        -- This prevents button bounce from immediately restarting
                        -- inference (inference takes only ~75 us, bounce lasts ~10 ms)
                        if wait_counter < 1000000 then
                            wait_counter <= wait_counter + 1;
                        elsif btn_rising(1) = '1' then
                            sample_counter <= 0;
                            wait_counter <= 0;
                            state <= START_INFERENCE;
                        end if;

                end case;
            end if;
        end if;
    end process;

    -- ========================================================================
    -- LED OUTPUTS
    -- ========================================================================

    led(0) <= classification;  -- 0=Normal, 1=Abnormal
    led(1) <= '1' when (state = SEND_SAMPLES or state = START_INFERENCE or state = WAIT_DONE) else '0';  -- Busy
    led(2) <= '1' when (state = IDLE or state = DISPLAY_RESULT) else '0';  -- Ready
    led(3) <= '0';  -- Error indicator (reserved)

    -- ========================================================================
    -- CNN INSTANTIATION
    -- ========================================================================

    cnn_inst: cnn_training_system_real_inference
        generic map(
            INPUT_LENGTH      => 64,
            INPUT_CHANNELS    => 1,
            CONV_OUTPUT_CH    => 8,
            KERNEL_SIZE       => 5,
            NUM_MAC_UNITS     => NUM_MAC_UNITS,  -- Parameterized!
            LINEAR_OUTPUT     => 1,
            DATA_WIDTH        => DATA_WIDTH,
            WEIGHT_WIDTH      => DATA_WIDTH,
            GRAD_WIDTH        => DATA_WIDTH,
            LOSS_WIDTH        => 32,
            ACCUM_WIDTH       => 32,
            FRAC_BITS         => FRAC_BITS,
            LOSS_FRAC_BITS    => FRAC_BITS,
            LR_FRAC_BITS      => FRAC_BITS,
            LEARNING_RATE     => 1
        )
        port map(
            clk => clk,
            rst => cnn_rst,
            inference_mode => cnn_inference_mode,
            train_sample => cnn_sample,
            train_sample_valid => cnn_sample_valid,
            train_target => cnn_target,
            train_start => cnn_start,
            train_ready => cnn_ready,
            train_loss => train_loss,
            train_loss_valid => train_loss_valid,
            train_prediction => cnn_prediction,
            train_done => cnn_done,
            conv_kernel_we => conv_we,
            conv_kernel_data => conv_data,
            conv_output_ch_addr => conv_out_ch_addr,
            conv_input_ch_addr => conv_in_ch_addr,
            conv_kernel_pos_addr => conv_k_pos_addr,
            linear_weight_we => linear_we,
            linear_weight_data => linear_data,
            linear_weight_out_addr => linear_out_addr,
            linear_weight_in_addr => linear_in_addr,
            linear_bias_we => bias_we,
            linear_bias_data => bias_data,
            linear_bias_out_addr => bias_out_addr,
            debug_state => debug_state,
            debug_conv_valid => debug_conv_valid,
            debug_linear_valid => debug_linear_valid,
            debug_conv_output_count => debug_conv_output_count,
            debug_sample_counter => debug_sample_counter,
            debug_conv_out_ch0 => debug_conv_out_ch0,
            debug_relu_out_ch0 => debug_relu_out_ch0,
            debug_linear_in_ch0 => debug_linear_in_ch0
        );

end architecture;
