--------------------------------------------------------------------------------
-- Skeleton wrapper for CNN inference in FPGA testing framework
--
-- This translates between the simple skeleton interface:
--   (ADR, DATA_IN, TRGG_START_CALC, DATA_OUT, RDY)
-- and the CNN's complex interface:
--   (weight loading ports, streaming samples, train_start, train_prediction)
--
-- Protocol (from PC via Python):
--   Phase 1 - Load weights:
--     Write ADR 0-39:  Conv weights (8 channels x 5 kernel positions)
--     Write ADR 40-47: Linear weights (8 values)
--     Write ADR 48:    Linear bias
--     TRGG_START_CALC: Finish weight loading, switch to sample mode
--
--   Phase 2 - Send samples & run inference:
--     Write ADR 0-63:  ECG input samples (64 values, Q8.8 format)
--     TRGG_START_CALC: Start CNN inference
--     Read  ADR 0:     Get prediction result (16-bit)
--     RDY goes high when inference is complete
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.counter_pkg.all;

entity SKELETON_CNN is
    generic(
        BITWIDTH_IN  : integer := 16;
        BITWIDTH_SYS : integer := 16;
        BITWIDTH_HEAD: integer := 26;
        BITWIDTH_ADR : integer := 6
    );
    port(
        CLK_SYS         : in  std_logic;
        RSTN             : in  std_logic;
        EN               : in  std_logic;
        TRGG_START_CALC  : in  std_logic;
        RnW              : in  std_logic;
        ADR              : in  std_logic_vector(BITWIDTH_ADR-1 downto 0);
        DATA_IN          : in  std_logic_vector(BITWIDTH_SYS-1 downto 0);
        DATA_OUT         : out std_logic_vector(BITWIDTH_SYS-1 downto 0);
        DATA_HEAD        : out std_logic_vector(BITWIDTH_HEAD-1 downto 0);
        RDY              : out std_logic
    );
end SKELETON_CNN;

architecture behavioral of SKELETON_CNN is

    -- ========================================================================
    -- CNN CONFIGURATION (must match the CNN generics)
    -- ========================================================================
    constant INPUT_LENGTH   : integer := 64;
    constant INPUT_CHANNELS : integer := 1;
    constant CONV_OUTPUT_CH : integer := 8;
    constant KERNEL_SIZE    : integer := 5;
    constant NUM_MAC_UNITS  : integer := 4;
    constant LINEAR_OUTPUT  : integer := 1;
    constant DATA_WIDTH     : integer := 16;
    constant FRAC_BITS      : integer := 8;

    -- Weight counts
    constant NUM_CONV_WEIGHTS   : integer := CONV_OUTPUT_CH * INPUT_CHANNELS * KERNEL_SIZE; -- 40
    constant NUM_LINEAR_WEIGHTS : integer := LINEAR_OUTPUT * CONV_OUTPUT_CH;                 -- 8
    constant NUM_LINEAR_BIAS    : integer := LINEAR_OUTPUT;                                  -- 1
    -- Total = 49, fits in addresses 0-48

    -- Header metadata for Python API
    -- Type 7 = Neural Network
    -- 64 inputs, 1 output, 16-bit in, 16-bit out
    constant NUM_INPUTS  : integer := 64;
    constant NUM_OUTPUTS : integer := 1;
    -- Header format: DUT_TYPE(4) & NUM_INPUTS(6) & NUM_OUTPUTS(6) & BW_IN(5) & BW_OUT(5) = 26 bits

    -- ========================================================================
    -- SKELETON STATE MACHINE
    -- ========================================================================
    type state_t is (
        LOAD_WEIGHTS,       -- Phase 1: accept weight writes via ADR/DATA_IN
        LOAD_WEIGHTS_EXEC,  -- Actively writing weights to CNN one by one
        READY_FOR_SAMPLES,  -- Phase 2: accept sample writes
        STREAM_SAMPLES,     -- Streaming buffered samples to CNN
        WAIT_INFERENCE,     -- Waiting for CNN to finish
        RESULT_READY        -- Prediction available on DATA_OUT
    );
    signal state : state_t := LOAD_WEIGHTS;

    -- ========================================================================
    -- WEIGHT STORAGE (written by PC, then loaded into CNN)
    -- ========================================================================
    type weight_array_t is array(0 to NUM_CONV_WEIGHTS + NUM_LINEAR_WEIGHTS + NUM_LINEAR_BIAS - 1) of
        std_logic_vector(DATA_WIDTH-1 downto 0);
    signal weight_storage : weight_array_t := (others => (others => '0'));
    signal weight_load_idx : integer range 0 to NUM_CONV_WEIGHTS + NUM_LINEAR_WEIGHTS + NUM_LINEAR_BIAS := 0;

    -- ========================================================================
    -- SAMPLE BUFFER (written by PC, then streamed to CNN)
    -- ========================================================================
    type sample_buffer_t is array(0 to INPUT_LENGTH-1) of
        std_logic_vector(DATA_WIDTH-1 downto 0);
    signal sample_buffer : sample_buffer_t := (others => (others => '0'));
    signal sample_stream_idx : integer range 0 to INPUT_LENGTH := 0;

    -- ========================================================================
    -- CNN SIGNALS
    -- ========================================================================
    signal cnn_rst              : std_logic := '1';
    signal cnn_train_sample     : std_logic_vector(INPUT_CHANNELS*DATA_WIDTH-1 downto 0);
    signal cnn_train_sample_valid : std_logic := '0';
    signal cnn_train_start      : std_logic := '0';
    signal cnn_train_ready      : std_logic;
    signal cnn_train_prediction : std_logic_vector(LINEAR_OUTPUT*DATA_WIDTH-1 downto 0);
    signal cnn_train_done       : std_logic;

    -- Weight loading signals to CNN
    signal cnn_conv_kernel_we       : std_logic := '0';
    signal cnn_conv_kernel_data     : std_logic_vector(DATA_WIDTH-1 downto 0) := (others => '0');
    signal cnn_conv_output_ch_addr  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0) := (others => '0');
    signal cnn_conv_input_ch_addr   : std_logic_vector(clog2(INPUT_CHANNELS)-1 downto 0) := (others => '0');
    signal cnn_conv_kernel_pos_addr : std_logic_vector(clog2(KERNEL_SIZE)-1 downto 0) := (others => '0');

    signal cnn_linear_weight_we       : std_logic := '0';
    signal cnn_linear_weight_data     : std_logic_vector(DATA_WIDTH-1 downto 0) := (others => '0');
    signal cnn_linear_weight_out_addr : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0) := (others => '0');
    signal cnn_linear_weight_in_addr  : std_logic_vector(clog2(CONV_OUTPUT_CH)-1 downto 0) := (others => '0');

    signal cnn_linear_bias_we       : std_logic := '0';
    signal cnn_linear_bias_data     : std_logic_vector(DATA_WIDTH-1 downto 0) := (others => '0');
    signal cnn_linear_bias_out_addr : std_logic_vector(clog2(LINEAR_OUTPUT)-1 downto 0) := (others => '0');

    -- Result latch
    signal result_reg : std_logic_vector(DATA_WIDTH-1 downto 0) := (others => '0');

begin

    -- ========================================================================
    -- OUTPUT ASSIGNMENTS
    -- ========================================================================
    -- Header: DUT_TYPE(4) & NUM_INPUTS(6) & NUM_OUTPUTS(6) & BW_IN(5) & BW_OUT(5) = 26 bits
    DATA_HEAD <= "0111"                                             -- Type 7: Neural Network
               & std_logic_vector(to_unsigned(NUM_INPUTS, 6))      -- 64 inputs
               & std_logic_vector(to_unsigned(NUM_OUTPUTS, 6))     -- 1 output
               & std_logic_vector(to_unsigned(BITWIDTH_IN, 5))     -- 16-bit input
               & std_logic_vector(to_unsigned(BITWIDTH_IN, 5));    -- 16-bit output

    DATA_OUT <= result_reg;
    RDY      <= '1' when state = RESULT_READY else '0';

    -- ========================================================================
    -- CNN INSTANCE
    -- ========================================================================
    cnn_inst: entity work.cnn_training_system_real_inference
        generic map(
            INPUT_LENGTH   => INPUT_LENGTH,
            INPUT_CHANNELS => INPUT_CHANNELS,
            CONV_OUTPUT_CH => CONV_OUTPUT_CH,
            KERNEL_SIZE    => KERNEL_SIZE,
            NUM_MAC_UNITS  => NUM_MAC_UNITS,
            LINEAR_OUTPUT  => LINEAR_OUTPUT,
            DATA_WIDTH     => DATA_WIDTH,
            WEIGHT_WIDTH   => DATA_WIDTH,
            GRAD_WIDTH     => DATA_WIDTH,
            LOSS_WIDTH     => 32,
            ACCUM_WIDTH    => 32,
            FRAC_BITS      => FRAC_BITS,
            LOSS_FRAC_BITS => FRAC_BITS,
            LR_FRAC_BITS   => FRAC_BITS,
            LEARNING_RATE  => 1
        )
        port map(
            clk            => CLK_SYS,
            rst            => cnn_rst,
            inference_mode => '1',  -- Always inference mode

            -- Training/inference interface
            train_sample       => cnn_train_sample,
            train_sample_valid => cnn_train_sample_valid,
            train_target       => (others => '0'),
            train_start        => cnn_train_start,
            train_ready        => cnn_train_ready,
            train_loss         => open,
            train_loss_valid   => open,
            train_prediction   => cnn_train_prediction,
            train_done         => cnn_train_done,

            -- Weight loading
            conv_kernel_we        => cnn_conv_kernel_we,
            conv_kernel_data      => cnn_conv_kernel_data,
            conv_output_ch_addr   => cnn_conv_output_ch_addr,
            conv_input_ch_addr    => cnn_conv_input_ch_addr,
            conv_kernel_pos_addr  => cnn_conv_kernel_pos_addr,
            linear_weight_we      => cnn_linear_weight_we,
            linear_weight_data    => cnn_linear_weight_data,
            linear_weight_out_addr => cnn_linear_weight_out_addr,
            linear_weight_in_addr => cnn_linear_weight_in_addr,
            linear_bias_we        => cnn_linear_bias_we,
            linear_bias_data      => cnn_linear_bias_data,
            linear_bias_out_addr  => cnn_linear_bias_out_addr,

            -- Debug (unused)
            debug_state             => open,
            debug_conv_valid        => open,
            debug_linear_valid      => open,
            debug_conv_output_count => open,
            debug_sample_counter    => open,
            debug_conv_out_ch0      => open,
            debug_relu_out_ch0      => open,
            debug_linear_in_ch0     => open
        );

    -- ========================================================================
    -- MAIN STATE MACHINE
    -- ========================================================================
    process(CLK_SYS)
        variable adr_int : integer;
    begin
        if rising_edge(CLK_SYS) then
            if RSTN = '0' or EN = '0' then
                -- Reset everything
                state <= LOAD_WEIGHTS;
                cnn_rst <= '1';
                cnn_train_sample_valid <= '0';
                cnn_train_start <= '0';
                cnn_conv_kernel_we <= '0';
                cnn_linear_weight_we <= '0';
                cnn_linear_bias_we <= '0';
                weight_load_idx <= 0;
                sample_stream_idx <= 0;
                result_reg <= (others => '0');

            else
                -- Default: deassert write enables and start signals
                cnn_conv_kernel_we <= '0';
                cnn_linear_weight_we <= '0';
                cnn_linear_bias_we <= '0';
                cnn_train_sample_valid <= '0';
                cnn_train_start <= '0';

                adr_int := to_integer(unsigned(ADR));

                case state is

                    -- ============================================
                    -- PHASE 1: PC writes weights to skeleton
                    -- ============================================
                    when LOAD_WEIGHTS =>
                        cnn_rst <= '1';  -- Keep CNN in reset while loading weights

                        -- Store weight when PC does a write (RnW = '0')
                        if RnW = '0' and adr_int <= 48 then
                            weight_storage(adr_int) <= DATA_IN;
                        end if;

                        -- First TRGG_START_CALC: done loading weights, start writing to CNN
                        if TRGG_START_CALC = '1' then
                            state <= LOAD_WEIGHTS_EXEC;
                            weight_load_idx <= 0;
                            cnn_rst <= '0';  -- Release CNN from reset
                        end if;

                    -- ============================================
                    -- Write stored weights into CNN's weight ports
                    -- (one weight per clock cycle)
                    -- ============================================
                    when LOAD_WEIGHTS_EXEC =>
                        if weight_load_idx < NUM_CONV_WEIGHTS then
                            -- Conv weights: ADR 0-39
                            -- Address mapping: idx = out_ch * KERNEL_SIZE + kernel_pos
                            cnn_conv_kernel_we <= '1';
                            cnn_conv_kernel_data <= weight_storage(weight_load_idx);
                            cnn_conv_output_ch_addr <= std_logic_vector(
                                to_unsigned(weight_load_idx / KERNEL_SIZE, clog2(CONV_OUTPUT_CH)));
                            cnn_conv_input_ch_addr <= (others => '0');  -- Only 1 input channel
                            cnn_conv_kernel_pos_addr <= std_logic_vector(
                                to_unsigned(weight_load_idx mod KERNEL_SIZE, clog2(KERNEL_SIZE)));
                            weight_load_idx <= weight_load_idx + 1;

                        elsif weight_load_idx < NUM_CONV_WEIGHTS + NUM_LINEAR_WEIGHTS then
                            -- Linear weights: ADR 40-47
                            cnn_linear_weight_we <= '1';
                            cnn_linear_weight_data <= weight_storage(weight_load_idx);
                            cnn_linear_weight_out_addr <= (others => '0');  -- Only 1 output
                            cnn_linear_weight_in_addr <= std_logic_vector(
                                to_unsigned(weight_load_idx - NUM_CONV_WEIGHTS, clog2(CONV_OUTPUT_CH)));
                            weight_load_idx <= weight_load_idx + 1;

                        elsif weight_load_idx < NUM_CONV_WEIGHTS + NUM_LINEAR_WEIGHTS + NUM_LINEAR_BIAS then
                            -- Linear bias: ADR 48
                            cnn_linear_bias_we <= '1';
                            cnn_linear_bias_data <= weight_storage(weight_load_idx);
                            cnn_linear_bias_out_addr <= (others => '0');
                            weight_load_idx <= weight_load_idx + 1;

                        else
                            -- All weights loaded, ready for samples
                            state <= READY_FOR_SAMPLES;
                            sample_stream_idx <= 0;
                        end if;

                    -- ============================================
                    -- PHASE 2: PC writes input samples
                    -- ============================================
                    when READY_FOR_SAMPLES =>
                        -- Store sample when PC does a write
                        if RnW = '0' and adr_int < INPUT_LENGTH then
                            sample_buffer(adr_int) <= DATA_IN;
                        end if;

                        -- Second TRGG_START_CALC: start streaming samples to CNN
                        if TRGG_START_CALC = '1' then
                            state <= STREAM_SAMPLES;
                            sample_stream_idx <= 0;
                            cnn_train_start <= '1';  -- Tell CNN to start
                        end if;

                    -- ============================================
                    -- Stream buffered samples to CNN one per cycle
                    -- ============================================
                    when STREAM_SAMPLES =>
                        if sample_stream_idx < INPUT_LENGTH then
                            cnn_train_sample <= sample_buffer(sample_stream_idx);
                            cnn_train_sample_valid <= '1';
                            sample_stream_idx <= sample_stream_idx + 1;
                        else
                            -- All samples sent, wait for CNN to finish
                            state <= WAIT_INFERENCE;
                        end if;

                    -- ============================================
                    -- Wait for CNN inference to complete
                    -- ============================================
                    when WAIT_INFERENCE =>
                        if cnn_train_done = '1' then
                            result_reg <= cnn_train_prediction;
                            state <= RESULT_READY;
                        end if;

                    -- ============================================
                    -- Result available, PC can read DATA_OUT
                    -- ============================================
                    when RESULT_READY =>
                        -- Stay here until next TRGG_START_CALC resets for new inference
                        if TRGG_START_CALC = '1' then
                            -- Reset CNN and go back to weight loading
                            cnn_rst <= '1';
                            state <= LOAD_WEIGHTS;
                        end if;

                end case;
            end if;
        end if;
    end process;

end behavioral;
