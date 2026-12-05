--------------------------------------------------------------------------------
-- CNN Training System for Real ECG5000 Binary Classification
--
-- Complete training pipeline integrating:
--   1. Trainable Conv1D (time-multiplexed, forward + backward pass)
--   2. ReLU activation (forward + backward pass)
--   3. Trainable Linear layer (forward + backward pass)
--   4. MSE Loss (loss computation + gradient)
--   5. SGD Optimizer (weight updates)
--
-- Architecture: Conv1D(1→8, k=5) → ReLU → Linear(8→1) → Output
--
-- Designed for real ECG5000 dataset:
--   - Input: 64 samples (resampled from 140)
--   - Output: Binary classification (normal=0, abnormal=1)
--   - 8 feature channels for better pattern extraction
--   - Kernel size 5 to capture QRS complex
--
-- Parameters: 49 total (40 conv + 8 linear weights + 1 bias)
--
-- NEW: Inference Mode
--   - Set inference_mode='1' to skip backward pass and optimizer
--   - FSM: IDLE → FORWARD_CONV → FORWARD_LINEAR → INFERENCE_DONE → IDLE
--   - Training: inference_mode='0' (default, full training pipeline)
--
-- Author: [Thesis Project]
-- Date: 2025-01-21 (Inference mode added)
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;  -- For clog2 function

entity cnn_training_system_real_inference is
    generic(
        -- Input configuration
        INPUT_LENGTH      : integer := 64;   -- ECG samples (resampled from 140)
        INPUT_CHANNELS    : integer := 1;    -- Single-channel ECG

        -- Conv layer configuration
        CONV_OUTPUT_CH    : integer := 8;    -- Output channels (feature extractors)
        KERNEL_SIZE       : integer := 5;    -- Kernel size (captures QRS complex)
        NUM_MAC_UNITS     : integer := 2;    -- Time-multiplexed MACs (fixed for now)

        -- Linear layer configuration
        LINEAR_OUTPUT     : integer := 1;    -- Binary classification (1 output)

        -- Data widths (Q8.8 for training precision)
        DATA_WIDTH        : integer := 16;
        WEIGHT_WIDTH      : integer := 16;
        GRAD_WIDTH        : integer := 16;
        LOSS_WIDTH        : integer := 32;
        ACCUM_WIDTH       : integer := 32;

        -- Fixed-point configuration (Q8.8)
        FRAC_BITS         : integer := 8;
        LOSS_FRAC_BITS    : integer := 8;
        LR_FRAC_BITS      : integer := 8;

        -- Training parameters
        LEARNING_RATE     : integer := 1;    -- 1/256 ≈ 0.004 (very low for stability)

        -- Backward pass control
        ENABLE_BACKWARD_G : boolean := true  -- Set false for inference-only (removes backward HW)
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- ================================================================
        -- MODE CONTROL
        -- ================================================================

        inference_mode : in std_logic;  -- '1' = inference only, '0' = training (default)

        -- ================================================================
        -- TRAINING INTERFACE
        -- ================================================================

        -- Training data input (streaming samples)
        train_sample      : in  std_logic_vector(INPUT_CHANNELS*DATA_WIDTH-1 downto 0);
        train_sample_valid: in  std_logic;
        train_target      : in  std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
        train_start       : in  std_logic;   -- Start training iteration
        train_ready       : out std_logic;   -- Ready for next sample

        -- Training outputs
        train_loss        : out std_logic_vector(LOSS_WIDTH-1 downto 0);
        train_loss_valid  : out std_logic;
        train_prediction  : out std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
        train_done        : out std_logic;   -- Training iteration complete

        -- ================================================================
        -- WEIGHT INITIALIZATION INTERFACE
        -- ================================================================

        -- Conv kernel loading
        conv_kernel_we        : in std_logic;
        conv_kernel_data      : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        conv_output_ch_addr   : in std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
        conv_input_ch_addr    : in std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0);
        conv_kernel_pos_addr  : in std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0);

        -- Linear weight loading
        linear_weight_we      : in std_logic;
        linear_weight_data    : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        linear_weight_out_addr: in std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);
        linear_weight_in_addr : in std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);

        -- Linear bias loading
        linear_bias_we        : in std_logic;
        linear_bias_data      : in std_logic_vector(WEIGHT_WIDTH-1 downto 0);
        linear_bias_out_addr  : in std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);

        -- ================================================================
        -- DEBUG/MONITORING
        -- ================================================================

        debug_state : out std_logic_vector(3 downto 0);
        debug_conv_valid : out std_logic;
        debug_linear_valid : out std_logic;

        -- Additional debug for inference issue
        debug_conv_output_count : out std_logic_vector(7 downto 0);
        debug_sample_counter    : out std_logic_vector(7 downto 0);
        debug_conv_out_ch0      : out std_logic_vector(DATA_WIDTH-1 downto 0);
        debug_relu_out_ch0      : out std_logic_vector(DATA_WIDTH-1 downto 0);
        debug_linear_in_ch0     : out std_logic_vector(DATA_WIDTH-1 downto 0)
    );
end cnn_training_system_real_inference;

architecture behavioral of cnn_training_system_real_inference is

    -- ========================================================================
    -- CONSTANTS
    -- ========================================================================

    -- Conv layer produces (INPUT_LENGTH - KERNEL_SIZE + 1) outputs per sequence
    -- 64 - 5 + 1 = 60 windows
    constant CONV_OUTPUT_LENGTH : integer := INPUT_LENGTH - KERNEL_SIZE + 1;

    -- Gradient input size for conv backward (INPUT_CHANNELS × KERNEL_SIZE)
    constant CONV_GRAD_INPUT_SIZE : integer := INPUT_CHANNELS * KERNEL_SIZE;

    -- Total conv weights (OUTPUT_CH × INPUT_CH × KERNEL_SIZE)
    -- 8 × 1 × 5 = 40
    constant CONV_WEIGHTS : integer := CONV_OUTPUT_CH * INPUT_CHANNELS * KERNEL_SIZE;
    constant CONV_BIASES  : integer := CONV_OUTPUT_CH;
    constant CONV_PARAMS  : integer := CONV_WEIGHTS;  -- No bias in this simple version

    -- Total linear weights (LINEAR_OUTPUT × CONV_OUTPUT_CH)
    -- 1 × 8 = 8
    constant LINEAR_WEIGHTS : integer := LINEAR_OUTPUT * CONV_OUTPUT_CH;
    constant LINEAR_BIASES  : integer := LINEAR_OUTPUT;
    constant LINEAR_PARAMS  : integer := LINEAR_WEIGHTS + LINEAR_BIASES;

    -- Total parameters: 40 + 8 + 1 = 49
    constant TOTAL_PARAMS : integer := CONV_PARAMS + LINEAR_PARAMS;
    constant MAX_PARAMS_ADDR : integer := 64;  -- Safe upper bound

    -- ========================================================================
    -- TRAINING STATE MACHINE
    -- ========================================================================

    type state_t is (
        IDLE,               -- Waiting for training sample
        FORWARD_CONV,       -- Conv forward pass (streaming)
        FORWARD_LINEAR,     -- Linear forward pass
        LOSS_COMPUTE,       -- Compute loss and gradient
        BACKWARD_LINEAR,    -- Linear backward pass
        BACKWARD_CONV,      -- Conv backward pass
        OPTIMIZER_UPDATE,   -- Update weights using optimizer
        TRAINING_DONE       -- Training iteration complete
    );

    signal state : state_t := IDLE;
    signal wait_cycles : integer range 0 to 10 := 0;  -- Wait counter (used for reset hold and TRAINING_DONE)

    -- ========================================================================
    -- INTERNAL SIGNALS
    -- ========================================================================

    -- Input sample counter
    signal sample_counter : integer range 0 to INPUT_LENGTH := 0;
    signal conv_output_count : integer range 0 to CONV_OUTPUT_LENGTH + 1 := 0;

    -- Conv layer signals
    signal conv_input_data   : std_logic_vector(INPUT_CHANNELS*DATA_WIDTH-1 downto 0);
    signal conv_input_valid  : std_logic;
    signal conv_output_data  : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal conv_output_valid : std_logic;
    signal conv_ready        : std_logic;

    -- Conv backward signals
    signal conv_backward_trigger : std_logic;
    signal conv_grad_output      : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal conv_grad_output_valid: std_logic;
    signal conv_grad_input_vector: std_logic_vector(CONV_GRAD_INPUT_SIZE*DATA_WIDTH-1 downto 0);
    signal conv_grad_input_valid : std_logic;
    signal conv_grad_weight_valid: std_logic;
    signal conv_grad_weight_data : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal conv_grad_weight_out_addr : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
    signal conv_grad_weight_in_addr  : std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0);
    signal conv_grad_weight_pos_addr : std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0);
    signal conv_grad_bias_vector : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal conv_grad_bias_valid  : std_logic;
    signal conv_backward_ready   : std_logic;

    -- ReLU signals
    signal relu_input_data   : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal relu_input_valid  : std_logic;
    signal relu_output_data  : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal relu_output_valid : std_logic;

    -- ReLU backward signals
    signal relu_grad_output_data : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal relu_grad_output_valid: std_logic;
    signal relu_grad_input_data  : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal relu_grad_input_valid : std_logic;

    -- Linear layer signals
    signal linear_input_data   : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal linear_input_valid  : std_logic;
    signal linear_output_data  : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal linear_output_valid : std_logic;
    signal linear_ready        : std_logic;

    -- Linear backward signals
    signal linear_backward_trigger : std_logic;
    signal linear_grad_output      : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal linear_grad_output_valid: std_logic;
    signal linear_grad_input_vector: std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);
    signal linear_grad_input_valid : std_logic;
    signal linear_grad_weight_valid: std_logic;
    signal linear_grad_weight_data : std_logic_vector(DATA_WIDTH-1 downto 0);
    signal linear_grad_weight_out_addr : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);
    signal linear_grad_weight_in_addr  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
    signal linear_grad_bias_vector : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal linear_grad_bias_valid  : std_logic;
    signal linear_backward_ready   : std_logic;

    -- Loss signals
    signal loss_prediction   : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal loss_target       : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal loss_compute_valid: std_logic;
    signal loss_value_int    : std_logic_vector(LOSS_WIDTH-1 downto 0);
    signal loss_valid_int    : std_logic;
    signal loss_grad_vector  : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal loss_grad_valid   : std_logic;
    signal loss_ready        : std_logic;

    -- Latched data
    signal latched_target    : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal latched_conv_out  : std_logic_vector(CONV_OUTPUT_CH*DATA_WIDTH-1 downto 0);

    -- Gradient storage
    type grad_array_t is array (0 to TOTAL_PARAMS-1) of std_logic_vector(GRAD_WIDTH-1 downto 0);
    signal gradient_storage : grad_array_t := (others => (others => '0'));

    -- Weight storage (local shadow copy for optimizer readback)
    -- This stores all trainable parameters so optimizer can read current values
    type weight_array_t is array (0 to TOTAL_PARAMS-1) of std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal weight_storage : weight_array_t := (others => (others => '0'));

    -- Gradient collection counters
    signal conv_grad_count   : integer range 0 to CONV_WEIGHTS := 0;
    signal linear_grad_count : integer range 0 to LINEAR_WEIGHTS := 0;
    signal linear_bias_collected : std_logic := '0';
    signal gradients_collected : std_logic := '0';

    -- Optimizer signals
    signal opt_gradient_data  : std_logic_vector(GRAD_WIDTH-1 downto 0);
    signal opt_param_in_data  : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal opt_param_addr     : std_logic_vector(clog2(MAX_PARAMS_ADDR)-1 downto 0);
    signal opt_update_valid   : std_logic;
    signal opt_param_out_data : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal opt_param_out_addr : std_logic_vector(clog2(MAX_PARAMS_ADDR)-1 downto 0);
    signal opt_param_out_valid: std_logic;
    signal opt_ready          : std_logic;

    -- Weight update control
    signal update_param_counter : integer range 0 to TOTAL_PARAMS := 0;
    signal weight_updates_done  : std_logic := '0';

    -- Internal weight loading signals (from optimizer)
    signal conv_kernel_we_int       : std_logic := '0';
    signal conv_kernel_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');
    signal conv_output_ch_addr_int  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0) := (others => '0');
    signal conv_input_ch_addr_int   : std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0) := (others => '0');
    signal conv_kernel_pos_addr_int : std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0) := (others => '0');

    signal linear_weight_we_int       : std_logic := '0';
    signal linear_weight_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');
    signal linear_weight_out_addr_int : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0) := (others => '0');
    signal linear_weight_in_addr_int  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0) := (others => '0');

    signal linear_bias_we_int       : std_logic := '0';
    signal linear_bias_data_int     : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');
    signal linear_bias_out_addr_int : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0) := (others => '0');

    -- Muxed signals (external OR optimizer)
    signal conv_kernel_we_mux       : std_logic;
    signal conv_kernel_data_mux     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal conv_output_ch_addr_mux  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);
    signal conv_input_ch_addr_mux   : std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0);
    signal conv_kernel_pos_addr_mux : std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0);

    signal linear_weight_we_mux       : std_logic;
    signal linear_weight_data_mux     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal linear_weight_out_addr_mux : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);
    signal linear_weight_in_addr_mux  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0);

    signal linear_bias_we_mux       : std_logic;
    signal linear_bias_data_mux     : std_logic_vector(WEIGHT_WIDTH-1 downto 0);
    signal linear_bias_out_addr_mux : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0);

    -- Weight reading signals (for optimizer)
    signal conv_kernel_rd_data       : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');
    signal linear_weight_rd_data     : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');
    signal linear_bias_rd_data       : std_logic_vector(WEIGHT_WIDTH-1 downto 0) := (others => '0');

begin

    -- ========================================================================
    -- COMPONENT INSTANTIATIONS
    -- ========================================================================

    -- Conv1D (trainable, time-multiplexed)
    conv_layer: entity work.conv1d_multichannel_mux_v1_trainable
        generic map(
            INPUT_WIDTH           => DATA_WIDTH,
            KERNEL_WIDTH          => WEIGHT_WIDTH,
            OUTPUT_WIDTH          => DATA_WIDTH,
            ACCUM_WIDTH           => ACCUM_WIDTH,
            INPUT_A_FRAC_BITS     => FRAC_BITS,
            INPUT_B_FRAC_BITS     => FRAC_BITS,
            OUTPUT_FRAC_BITS      => FRAC_BITS,
            KERNEL_SIZE           => KERNEL_SIZE,
            INPUT_CHANNELS        => INPUT_CHANNELS,
            OUTPUT_CHANNELS       => CONV_OUTPUT_CH,
            NUM_MAC_UNITS         => NUM_MAC_UNITS,
            INPUT_CH_ADDR_WIDTH   => clog2(INPUT_CHANNELS),
            OUTPUT_CH_ADDR_WIDTH  => clog2(CONV_OUTPUT_CH),
            KERNEL_POS_ADDR_WIDTH => clog2(KERNEL_SIZE),
            ENABLE_BACKWARD_G     => ENABLE_BACKWARD_G,
            DEBUG_G               => false
        )
        port map(
            clk             => clk,
            rst             => rst,

            -- Forward pass
            data_in         => conv_input_data,
            valid_in        => conv_input_valid,
            kernel_coeff    => conv_kernel_data_mux,
            kernel_we       => conv_kernel_we_mux,
            output_ch_addr  => conv_output_ch_addr_mux,
            input_ch_addr   => conv_input_ch_addr_mux,
            kernel_pos_addr => conv_kernel_pos_addr_mux,
            conv_out        => conv_output_data,
            valid_out       => conv_output_valid,
            ready_out       => conv_ready,

            -- Backward pass
            backward_trigger     => conv_backward_trigger,
            grad_output_vector   => conv_grad_output,
            grad_output_valid    => conv_grad_output_valid,
            grad_input_vector    => conv_grad_input_vector,
            grad_input_valid     => conv_grad_input_valid,
            grad_weight_valid    => conv_grad_weight_valid,
            grad_weight_data     => conv_grad_weight_data,
            grad_weight_out_addr => conv_grad_weight_out_addr,
            grad_weight_in_addr  => conv_grad_weight_in_addr,
            grad_weight_pos_addr => conv_grad_weight_pos_addr,
            grad_bias_vector     => conv_grad_bias_vector,
            grad_bias_valid      => conv_grad_bias_valid,
            backward_ready       => conv_backward_ready
        );

    -- ReLU activation (trainable)
    relu_layer: entity work.relu_simple
        generic map(
            NUM_CHANNELS => CONV_OUTPUT_CH,
            DATA_WIDTH   => DATA_WIDTH,
            FRAC_BITS    => FRAC_BITS
        )
        port map(
            clk       => clk,
            rst       => rst,

            -- Forward pass
            data_in   => relu_input_data,
            valid_in  => relu_input_valid,
            data_out  => relu_output_data,
            valid_out => relu_output_valid,

            -- Backward pass
            grad_output_data  => relu_grad_output_data,
            grad_output_valid => relu_grad_output_valid,
            grad_input_data   => relu_grad_input_data,
            grad_input_valid  => relu_grad_input_valid
        );

    -- Linear layer (trainable)
    linear_layer: entity work.linear_layer
        generic map(
            INPUT_SIZE       => CONV_OUTPUT_CH,
            OUTPUT_SIZE      => LINEAR_OUTPUT,
            INPUT_WIDTH      => DATA_WIDTH,
            WEIGHT_WIDTH     => WEIGHT_WIDTH,
            OUTPUT_WIDTH     => DATA_WIDTH,
            ACCUM_WIDTH      => ACCUM_WIDTH,
            INPUT_FRAC_BITS  => FRAC_BITS,
            WEIGHT_FRAC_BITS => FRAC_BITS,
            OUTPUT_FRAC_BITS => FRAC_BITS,
            ENABLE_BACKWARD_G => ENABLE_BACKWARD_G
        )
        port map(
            clk         => clk,
            rst         => rst,

            -- Forward pass
            input_vector  => linear_input_data,
            input_valid   => linear_input_valid,
            output_vector => linear_output_data,
            output_valid  => linear_output_valid,
            ready         => linear_ready,

            -- Weight loading
            weight_we       => linear_weight_we_mux,
            weight_data     => linear_weight_data_mux,
            weight_out_addr => linear_weight_out_addr_mux,
            weight_in_addr  => linear_weight_in_addr_mux,

            -- Weight reading (directly from storage)
            weight_re          => '0',
            weight_rd_data     => open,
            weight_rd_out_addr => (others => '0'),
            weight_rd_in_addr  => (others => '0'),

            -- Bias loading
            bias_we         => linear_bias_we_mux,
            bias_data       => linear_bias_data_mux,
            bias_out_addr   => linear_bias_out_addr_mux,

            -- Bias reading
            bias_re         => '0',
            bias_rd_data    => open,
            bias_rd_out_addr => (others => '0'),

            -- Backward pass
            backward_trigger     => linear_backward_trigger,
            grad_output_vector   => linear_grad_output,
            grad_output_valid    => linear_grad_output_valid,
            grad_input_vector    => linear_grad_input_vector,
            grad_input_valid     => linear_grad_input_valid,
            grad_weight_valid    => linear_grad_weight_valid,
            grad_weight_data     => linear_grad_weight_data,
            grad_weight_out_addr => linear_grad_weight_out_addr,
            grad_weight_in_addr  => linear_grad_weight_in_addr,
            grad_bias_vector     => linear_grad_bias_vector,
            grad_bias_valid      => linear_grad_bias_valid,
            backward_ready       => linear_backward_ready
        );

    -- MSE Loss
    loss_inst: entity work.mse_loss
        generic map(
            NUM_OUTPUTS    => LINEAR_OUTPUT,
            DATA_WIDTH     => DATA_WIDTH,
            LOSS_WIDTH     => LOSS_WIDTH,
            ACCUM_WIDTH    => 48,
            DATA_FRAC_BITS => FRAC_BITS,
            LOSS_FRAC_BITS => LOSS_FRAC_BITS,
            COMPUTE_LOSS_G => true
        )
        port map(
            clk => clk,
            rst => rst,
            prediction_vector => loss_prediction,
            target_vector     => loss_target,
            compute_valid     => loss_compute_valid,
            loss_value        => loss_value_int,
            loss_valid        => loss_valid_int,
            grad_prediction_vector => loss_grad_vector,
            grad_valid        => loss_grad_valid,
            ready             => loss_ready
        );

    -- SGD Optimizer
    optimizer_inst: entity work.sgd_optimizer
        generic map(
            MAX_PARAMS      => MAX_PARAMS_ADDR,
            PARAM_WIDTH     => WEIGHT_WIDTH,
            GRAD_WIDTH      => GRAD_WIDTH,
            PARAM_FRAC_BITS => FRAC_BITS,
            GRAD_FRAC_BITS  => FRAC_BITS,
            LR_FRAC_BITS    => LR_FRAC_BITS,
            LEARNING_RATE   => LEARNING_RATE
        )
        port map(
            clk => clk,
            rst => rst,
            gradient_data   => opt_gradient_data,
            param_in_data   => opt_param_in_data,
            param_addr      => opt_param_addr,
            update_valid    => opt_update_valid,
            param_out_data  => opt_param_out_data,
            param_out_addr  => opt_param_out_addr,
            param_out_valid => opt_param_out_valid,
            ready           => opt_ready
        );

    -- ========================================================================
    -- TRAINING STATE MACHINE
    -- ========================================================================

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= IDLE;
                sample_counter <= 0;
                conv_output_count <= 0;
                conv_input_valid <= '0';
                linear_input_valid <= '0';
                loss_compute_valid <= '0';
                linear_backward_trigger <= '0';
                conv_backward_trigger <= '0';
                linear_grad_output_valid <= '0';
                conv_grad_output_valid <= '0';
                latched_target <= (others => '0');
                latched_conv_out <= (others => '0');
                conv_grad_count <= 0;
                linear_grad_count <= 0;
                linear_bias_collected <= '0';
                gradients_collected <= '0';
                update_param_counter <= 0;
                weight_updates_done <= '0';
                opt_update_valid <= '0';

            else
                -- Default signals
                conv_input_valid <= '0';
                loss_compute_valid <= '0';

                case state is

                    when IDLE =>
                        sample_counter <= 0;
                        conv_output_count <= 0;
                        wait_cycles <= 0;
                        conv_grad_count <= 0;
                        linear_grad_count <= 0;
                        linear_bias_collected <= '0';
                        gradients_collected <= '0';
                        update_param_counter <= 0;
                        weight_updates_done <= '0';

                        if train_start = '1' then
                            latched_target <= train_target;
                            state <= FORWARD_CONV;
                        end if;

                    when FORWARD_CONV =>
                        -- Stream input samples to conv layer
                        -- NOTE: Don't check conv_ready - samples may be dropped but that's OK
                        -- The training version also works this way
                        if train_sample_valid = '1' and sample_counter < INPUT_LENGTH then
                            conv_input_data <= train_sample;
                            conv_input_valid <= '1';
                            sample_counter <= sample_counter + 1;
                        end if;

                        -- When conv produces output, latch it and apply ReLU
                        -- Also count which output window we're on
                        if conv_output_valid = '1' then
                            latched_conv_out <= conv_output_data;
                            relu_input_data <= conv_output_data;
                            relu_input_valid <= '1';
                            conv_output_count <= conv_output_count + 1;  -- Track window number
                        else
                            relu_input_valid <= '0';
                        end if;

                        -- Wait until conv produces the LAST output (window 59 = output #60)
                        -- CONV_OUTPUT_LENGTH = INPUT_LENGTH - KERNEL_SIZE + 1 = 64 - 5 + 1 = 60
                        -- This ensures we use the final window that has seen all input data
                        if conv_output_count = CONV_OUTPUT_LENGTH then
                            -- Use the last ReLU output for linear layer
                            linear_input_data <= relu_output_data;
                            linear_input_valid <= '1';
                            state <= FORWARD_LINEAR;
                        end if;

                    when FORWARD_LINEAR =>
                        linear_input_valid <= '0';

                        if linear_output_valid = '1' then
                            loss_prediction <= linear_output_data;
                            loss_target <= latched_target;

                            -- Check mode: inference or training
                            if inference_mode = '1' then
                                -- Inference mode: skip loss computation and backward pass
                                state <= TRAINING_DONE;
                            else
                                -- Training mode: compute loss and perform backprop
                                loss_compute_valid <= '1';
                                state <= LOSS_COMPUTE;
                            end if;
                        end if;

                    when LOSS_COMPUTE =>
                        loss_compute_valid <= '0';

                        if loss_grad_valid = '1' then
                            -- Start backward pass with loss gradient
                            linear_grad_output <= loss_grad_vector;
                            linear_grad_output_valid <= '1';
                            linear_backward_trigger <= '1';
                            state <= BACKWARD_LINEAR;
                        end if;

                    when BACKWARD_LINEAR =>
                        -- Keep trigger signals high until linear layer responds
                        if linear_grad_weight_valid = '1' or linear_backward_ready = '1' then
                            linear_grad_output_valid <= '0';
                            linear_backward_trigger <= '0';
                        end if;

                        -- Collect linear gradients
                        if linear_grad_weight_valid = '1' then
                            -- Store at offset CONV_PARAMS
                            gradient_storage(CONV_PARAMS + linear_grad_count) <= linear_grad_weight_data;
                            linear_grad_count <= linear_grad_count + 1;
                        end if;

                        if linear_grad_bias_valid = '1' then
                            -- Store bias gradient after weights
                            gradient_storage(CONV_PARAMS + LINEAR_WEIGHTS) <= linear_grad_bias_vector(DATA_WIDTH-1 downto 0);
                            linear_bias_collected <= '1';
                        end if;

                        -- When linear grad_input is valid, propagate through ReLU to conv
                        if linear_grad_input_valid = '1' then
                            relu_grad_output_data <= linear_grad_input_vector;
                            relu_grad_output_valid <= '1';
                        else
                            relu_grad_output_valid <= '0';
                        end if;

                        -- When ReLU backward produces output, trigger conv backward
                        -- BUT WAIT for linear layer to finish streaming all gradients before transitioning
                        if relu_grad_input_valid = '1' then
                            conv_grad_output <= relu_grad_input_data;
                            conv_grad_output_valid <= '1';
                            conv_backward_trigger <= '1';
                        end if;

                        -- Only transition to BACKWARD_CONV when linear backward is COMPLETE
                        -- This ensures all linear gradients are collected before moving on
                        if linear_backward_ready = '1' and relu_grad_input_valid = '1' then
                            state <= BACKWARD_CONV;
                        end if;

                    when BACKWARD_CONV =>
                        -- Keep grad_output and trigger high until we start receiving gradients
                        -- Then disable once backward is complete
                        if conv_grad_weight_valid = '1' or conv_backward_ready = '1' then
                            conv_grad_output_valid <= '0';
                            conv_backward_trigger <= '0';
                        end if;
                        -- Note: conv_grad_output_valid and conv_backward_trigger stay '1'
                        -- until conv starts responding

                        -- Collect conv gradients
                        if conv_grad_weight_valid = '1' then
                            -- Calculate linear index
                            gradient_storage(conv_grad_count) <= conv_grad_weight_data;
                            conv_grad_count <= conv_grad_count + 1;
                        end if;

                        -- Check if all gradients collected
                        if conv_grad_count = CONV_WEIGHTS and
                           linear_grad_count = LINEAR_WEIGHTS and
                           linear_bias_collected = '1' then
                            gradients_collected <= '1';
                            state <= OPTIMIZER_UPDATE;
                        end if;

                        -- Also check conv backward ready
                        if conv_backward_ready = '1' and
                           linear_grad_count = LINEAR_WEIGHTS and
                           linear_bias_collected = '1' then
                            gradients_collected <= '1';
                            state <= OPTIMIZER_UPDATE;
                        end if;

                    when OPTIMIZER_UPDATE =>
                        if update_param_counter < TOTAL_PARAMS then
                            if opt_ready = '1' and opt_update_valid = '0' then
                                opt_gradient_data <= gradient_storage(update_param_counter);
                                opt_param_addr <= std_logic_vector(to_unsigned(update_param_counter, clog2(MAX_PARAMS_ADDR)));
                                -- opt_param_in_data set by readback logic
                                opt_update_valid <= '1';
                            elsif opt_update_valid = '1' then
                                opt_update_valid <= '0';
                                update_param_counter <= update_param_counter + 1;
                            end if;
                        else
                            weight_updates_done <= '1';
                            state <= TRAINING_DONE;
                        end if;

                    when TRAINING_DONE =>
                        -- train_done and train_loss automatically set by output assignments

                        -- Return to IDLE after a few cycles
                        if wait_cycles >= 2 then
                            wait_cycles <= 0;
                            state <= IDLE;
                        else
                            wait_cycles <= wait_cycles + 1;
                        end if;

                end case;
            end if;
        end if;
    end process;

    -- ========================================================================
    -- WEIGHT WRITE-BACK LOGIC (from optimizer)
    -- ========================================================================

    process(clk)
        variable param_num : integer;
        variable conv_idx : integer;
        variable out_ch, in_ch, k_pos : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                conv_kernel_we_int <= '0';
                linear_weight_we_int <= '0';
                linear_bias_we_int <= '0';

            elsif opt_param_out_valid = '1' then
                param_num := to_integer(unsigned(opt_param_out_addr));

                if param_num < CONV_PARAMS then
                    -- Conv kernel update
                    conv_kernel_we_int <= '1';
                    conv_kernel_data_int <= opt_param_out_data;

                    -- Decode: param_num = out_ch * (INPUT_CHANNELS * KERNEL_SIZE) + in_ch * KERNEL_SIZE + k_pos
                    out_ch := param_num / (INPUT_CHANNELS * KERNEL_SIZE);
                    conv_idx := param_num mod (INPUT_CHANNELS * KERNEL_SIZE);
                    in_ch := conv_idx / KERNEL_SIZE;
                    k_pos := conv_idx mod KERNEL_SIZE;

                    conv_output_ch_addr_int <= std_logic_vector(to_unsigned(out_ch, clog2(CONV_OUTPUT_CH)));
                    conv_input_ch_addr_int <= std_logic_vector(to_unsigned(in_ch, clog2(INPUT_CHANNELS)));
                    conv_kernel_pos_addr_int <= std_logic_vector(to_unsigned(k_pos, clog2(KERNEL_SIZE)));

                    linear_weight_we_int <= '0';
                    linear_bias_we_int <= '0';

                elsif param_num < CONV_PARAMS + LINEAR_WEIGHTS then
                    -- Linear weight update
                    linear_weight_we_int <= '1';
                    linear_weight_data_int <= opt_param_out_data;

                    conv_idx := param_num - CONV_PARAMS;
                    out_ch := conv_idx / CONV_OUTPUT_CH;
                    in_ch := conv_idx mod CONV_OUTPUT_CH;

                    linear_weight_out_addr_int <= std_logic_vector(to_unsigned(out_ch, clog2(LINEAR_OUTPUT)));
                    linear_weight_in_addr_int <= std_logic_vector(to_unsigned(in_ch, clog2(CONV_OUTPUT_CH)));

                    conv_kernel_we_int <= '0';
                    linear_bias_we_int <= '0';

                else
                    -- Linear bias update
                    linear_bias_we_int <= '1';
                    linear_bias_data_int <= opt_param_out_data;
                    linear_bias_out_addr_int <= (others => '0');

                    conv_kernel_we_int <= '0';
                    linear_weight_we_int <= '0';
                end if;
            else
                conv_kernel_we_int <= '0';
                linear_weight_we_int <= '0';
                linear_bias_we_int <= '0';
            end if;
        end if;
    end process;

    -- ========================================================================
    -- WEIGHT STORAGE MANAGEMENT
    -- ========================================================================
    -- Maintains local copy of all weights for optimizer readback
    -- Updated on: (1) Initial weight loading, (2) Optimizer updates

    process(clk)
        variable param_idx : integer;
        variable out_ch_int, in_ch_int, k_pos_int : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                weight_storage <= (others => (others => '0'));

            else
                -- Capture initial conv kernel weights during external loading
                if conv_kernel_we = '1' then
                    out_ch_int := to_integer(unsigned(conv_output_ch_addr));
                    in_ch_int := to_integer(unsigned(conv_input_ch_addr));
                    k_pos_int := to_integer(unsigned(conv_kernel_pos_addr));
                    -- Linear index: out_ch * (INPUT_CHANNELS * KERNEL_SIZE) + in_ch * KERNEL_SIZE + k_pos
                    param_idx := out_ch_int * (INPUT_CHANNELS * KERNEL_SIZE) + in_ch_int * KERNEL_SIZE + k_pos_int;
                    weight_storage(param_idx) <= conv_kernel_data;
                end if;

                -- Capture initial linear weights during external loading
                if linear_weight_we = '1' then
                    out_ch_int := to_integer(unsigned(linear_weight_out_addr));
                    in_ch_int := to_integer(unsigned(linear_weight_in_addr));
                    -- Linear index: CONV_PARAMS + out * CONV_OUTPUT_CH + in
                    param_idx := CONV_PARAMS + out_ch_int * CONV_OUTPUT_CH + in_ch_int;
                    weight_storage(param_idx) <= linear_weight_data;
                end if;

                -- Capture initial linear bias during external loading
                if linear_bias_we = '1' then
                    out_ch_int := to_integer(unsigned(linear_bias_out_addr));
                    -- Linear index: CONV_PARAMS + LINEAR_WEIGHTS + out
                    param_idx := CONV_PARAMS + LINEAR_WEIGHTS + out_ch_int;
                    weight_storage(param_idx) <= linear_bias_data;
                end if;

                -- Update weight storage when optimizer outputs new values
                if opt_param_out_valid = '1' then
                    param_idx := to_integer(unsigned(opt_param_out_addr));
                    if param_idx < TOTAL_PARAMS then
                        weight_storage(param_idx) <= opt_param_out_data;
                    end if;
                end if;
            end if;
        end if;
    end process;

    -- ========================================================================
    -- SIGNAL MUXING (external has priority)
    -- ========================================================================

    conv_kernel_we_mux       <= conv_kernel_we when conv_kernel_we = '1' else conv_kernel_we_int;
    conv_kernel_data_mux     <= conv_kernel_data when conv_kernel_we = '1' else conv_kernel_data_int;
    conv_output_ch_addr_mux  <= conv_output_ch_addr when conv_kernel_we = '1' else conv_output_ch_addr_int;
    conv_input_ch_addr_mux   <= conv_input_ch_addr when conv_kernel_we = '1' else conv_input_ch_addr_int;
    conv_kernel_pos_addr_mux <= conv_kernel_pos_addr when conv_kernel_we = '1' else conv_kernel_pos_addr_int;

    linear_weight_we_mux       <= linear_weight_we when linear_weight_we = '1' else linear_weight_we_int;
    linear_weight_data_mux     <= linear_weight_data when linear_weight_we = '1' else linear_weight_data_int;
    linear_weight_out_addr_mux <= linear_weight_out_addr when linear_weight_we = '1' else linear_weight_out_addr_int;
    linear_weight_in_addr_mux  <= linear_weight_in_addr when linear_weight_we = '1' else linear_weight_in_addr_int;

    linear_bias_we_mux       <= linear_bias_we when linear_bias_we = '1' else linear_bias_we_int;
    linear_bias_data_mux     <= linear_bias_data when linear_bias_we = '1' else linear_bias_data_int;
    linear_bias_out_addr_mux <= linear_bias_out_addr when linear_bias_we = '1' else linear_bias_out_addr_int;

    -- Weight readback for optimizer: use local weight storage
    -- This provides the current weight value for: new = old - lr × gradient
    opt_param_in_data <= weight_storage(update_param_counter) when update_param_counter < TOTAL_PARAMS
                         else (others => '0');

    -- ========================================================================
    -- OUTPUT ASSIGNMENTS
    -- ========================================================================

    train_ready <= '1' when state = IDLE else '0';
    train_done <= '1' when state = TRAINING_DONE else '0';

    -- In inference mode, loss is not computed (set to 0)
    train_loss <= (others => '0') when inference_mode = '1' else loss_value_int;
    train_loss_valid <= '0' when inference_mode = '1' else loss_valid_int;

    train_prediction <= linear_output_data;

    debug_state <= "0000" when state = IDLE else
                   "0001" when state = FORWARD_CONV else
                   "0010" when state = FORWARD_LINEAR else
                   "0011" when state = LOSS_COMPUTE else
                   "0100" when state = BACKWARD_LINEAR else
                   "0101" when state = BACKWARD_CONV else
                   "0110" when state = OPTIMIZER_UPDATE else
                   "0111" when state = TRAINING_DONE else
                   "1111";

    debug_conv_valid <= conv_output_valid;
    debug_linear_valid <= linear_output_valid;

    -- Debug signals for inference issue
    debug_conv_output_count <= std_logic_vector(to_unsigned(conv_output_count, 8));
    debug_sample_counter <= std_logic_vector(to_unsigned(sample_counter, 8));
    debug_conv_out_ch0 <= conv_output_data(DATA_WIDTH-1 downto 0);
    debug_relu_out_ch0 <= relu_output_data(DATA_WIDTH-1 downto 0);
    debug_linear_in_ch0 <= linear_input_data(DATA_WIDTH-1 downto 0);

end behavioral;
