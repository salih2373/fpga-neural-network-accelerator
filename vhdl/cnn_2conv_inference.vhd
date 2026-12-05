-- =============================================================================
-- 2-Conv CNN Inference System for Latency/Throughput Study
--
-- Architecture: Conv1(1→8, k=5) → ReLU1 → Conv2(8→16, k=3) → ReLU2 → Linear(16→1)
--
-- Key feature: Independent MAC counts per conv layer to study bottleneck effects.
-- Inference-only (no backward pass).
--
-- Author: Salih (Thesis Project)
-- Date: 2026-03-15
-- =============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;
use work.counter_pkg.all;

entity cnn_2conv_inference is
    generic(
        -- Independent MAC counts per conv layer
        NUM_MAC_UNITS_CONV1 : integer := 2;
        NUM_MAC_UNITS_CONV2 : integer := 2;

        -- Network architecture (fixed for study)
        CONV1_INPUT_CH    : integer := 1;
        CONV1_OUTPUT_CH   : integer := 8;
        CONV1_KERNEL_SIZE : integer := 5;
        CONV2_OUTPUT_CH   : integer := 16;
        CONV2_KERNEL_SIZE : integer := 3;
        INPUT_LENGTH      : integer := 64;
        LINEAR_OUTPUT     : integer := 1;

        -- Data widths (Q8.8)
        DATA_WIDTH   : integer := 16;
        WEIGHT_WIDTH : integer := 16;
        ACCUM_WIDTH  : integer := 32;
        FRAC_BITS    : integer := 8
    );
    port(
        clk : in std_logic;
        rst : in std_logic;

        -- Input sample streaming
        sample_data  : in  std_logic_vector(CONV1_INPUT_CH * DATA_WIDTH - 1 downto 0);
        sample_valid : in  std_logic;

        -- Start inference trigger
        start        : in  std_logic;

        -- Conv1 kernel loading
        conv1_kernel_we       : in std_logic;
        conv1_kernel_data     : in std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        conv1_output_ch_addr  : in std_logic_vector(clog2(CONV1_OUTPUT_CH) - 1 downto 0);
        conv1_input_ch_addr   : in std_logic_vector(clog2(CONV1_INPUT_CH) - 1 downto 0);
        conv1_kernel_pos_addr : in std_logic_vector(clog2(CONV1_KERNEL_SIZE) - 1 downto 0);

        -- Conv2 kernel loading
        conv2_kernel_we       : in std_logic;
        conv2_kernel_data     : in std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        conv2_output_ch_addr  : in std_logic_vector(clog2(CONV2_OUTPUT_CH) - 1 downto 0);
        conv2_input_ch_addr   : in std_logic_vector(clog2(CONV1_OUTPUT_CH) - 1 downto 0);
        conv2_kernel_pos_addr : in std_logic_vector(clog2(CONV2_KERNEL_SIZE) - 1 downto 0);

        -- Linear weight loading
        linear_weight_we       : in std_logic;
        linear_weight_data     : in std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        linear_weight_out_addr : in std_logic_vector(clog2(LINEAR_OUTPUT) - 1 downto 0);
        linear_weight_in_addr  : in std_logic_vector(clog2(CONV2_OUTPUT_CH) - 1 downto 0);

        -- Linear bias loading
        linear_bias_we       : in std_logic;
        linear_bias_data     : in std_logic_vector(WEIGHT_WIDTH - 1 downto 0);
        linear_bias_out_addr : in std_logic_vector(clog2(LINEAR_OUTPUT) - 1 downto 0);

        -- Output
        prediction    : out std_logic_vector(LINEAR_OUTPUT * DATA_WIDTH - 1 downto 0);
        done          : out std_logic;
        ready         : out std_logic;

        -- Debug
        debug_state            : out std_logic_vector(3 downto 0);
        debug_conv1_valid      : out std_logic;
        debug_conv2_valid      : out std_logic;
        debug_linear_valid     : out std_logic;
        debug_conv1_out_count  : out std_logic_vector(7 downto 0);
        debug_conv2_out_count  : out std_logic_vector(7 downto 0);
        debug_sample_counter   : out std_logic_vector(7 downto 0)
    );
end cnn_2conv_inference;

architecture rtl of cnn_2conv_inference is

    -- Derived constants
    constant CONV1_OUTPUT_LENGTH : integer := INPUT_LENGTH - CONV1_KERNEL_SIZE + 1;  -- 60
    constant CONV2_OUTPUT_LENGTH : integer := CONV1_OUTPUT_LENGTH - CONV2_KERNEL_SIZE + 1;  -- 58

    -- FSM
    type state_t is (IDLE, FORWARD_CONV1, WAIT_CONV2, FORWARD_LINEAR, DONE_STATE);
    signal state : state_t := IDLE;

    -- Sample counter
    signal sample_counter : integer range 0 to INPUT_LENGTH := 0;

    -- Conv1 interface signals
    signal conv1_data_in    : std_logic_vector(CONV1_INPUT_CH * DATA_WIDTH - 1 downto 0);
    signal conv1_valid_in   : std_logic := '0';
    signal conv1_out        : std_logic_vector(CONV1_OUTPUT_CH * DATA_WIDTH - 1 downto 0);
    signal conv1_valid_out  : std_logic;
    signal conv1_out_count  : integer range 0 to 255 := 0;

    -- ReLU1 interface signals
    signal relu1_out       : std_logic_vector(CONV1_OUTPUT_CH * DATA_WIDTH - 1 downto 0);
    signal relu1_valid_out : std_logic;

    -- Pulse filter between ReLU1 and Conv2
    signal relu1_valid_filtered : std_logic;
    -- Gate: only pass first CONV1_OUTPUT_LENGTH outputs to Conv2
    signal conv2_valid_gated    : std_logic;
    signal conv1_gated_count    : integer range 0 to 255 := 0;

    -- Conv2 interface signals
    signal conv2_out        : std_logic_vector(CONV2_OUTPUT_CH * DATA_WIDTH - 1 downto 0);
    signal conv2_valid_out  : std_logic;
    signal conv2_out_count  : integer range 0 to 255 := 0;

    -- ReLU2 interface signals
    signal relu2_out       : std_logic_vector(CONV2_OUTPUT_CH * DATA_WIDTH - 1 downto 0);
    signal relu2_valid_out : std_logic;

    -- Linear interface signals
    signal linear_input_data  : std_logic_vector(CONV2_OUTPUT_CH * DATA_WIDTH - 1 downto 0);
    signal linear_input_valid : std_logic := '0';
    signal linear_out         : std_logic_vector(LINEAR_OUTPUT * DATA_WIDTH - 1 downto 0);
    signal linear_out_valid   : std_logic;

    -- Latched prediction
    signal latched_prediction : std_logic_vector(LINEAR_OUTPUT * DATA_WIDTH - 1 downto 0);

begin

    -- =========================================================================
    -- Component Instantiations
    -- =========================================================================

    -- Conv1: 1→8 channels, kernel=5
    conv1_inst: entity work.conv1d_multichannel_mux_v1_trainable
        generic map(
            INPUT_WIDTH           => DATA_WIDTH,
            KERNEL_WIDTH          => WEIGHT_WIDTH,
            OUTPUT_WIDTH          => DATA_WIDTH,
            ACCUM_WIDTH           => ACCUM_WIDTH,
            INPUT_A_FRAC_BITS     => FRAC_BITS,
            INPUT_B_FRAC_BITS     => FRAC_BITS,
            OUTPUT_FRAC_BITS      => FRAC_BITS,
            KERNEL_SIZE           => CONV1_KERNEL_SIZE,
            INPUT_CHANNELS        => CONV1_INPUT_CH,
            OUTPUT_CHANNELS       => CONV1_OUTPUT_CH,
            NUM_MAC_UNITS         => NUM_MAC_UNITS_CONV1,
            INPUT_CH_ADDR_WIDTH   => clog2(CONV1_INPUT_CH),
            OUTPUT_CH_ADDR_WIDTH  => clog2(CONV1_OUTPUT_CH),
            KERNEL_POS_ADDR_WIDTH => clog2(CONV1_KERNEL_SIZE),
            ENABLE_BACKWARD_G     => false,
            DEBUG_G               => false
        )
        port map(
            clk              => clk,
            rst              => rst,
            data_in          => conv1_data_in,
            valid_in         => conv1_valid_in,
            kernel_coeff     => conv1_kernel_data,
            kernel_we        => conv1_kernel_we,
            output_ch_addr   => conv1_output_ch_addr,
            input_ch_addr    => conv1_input_ch_addr,
            kernel_pos_addr  => conv1_kernel_pos_addr,
            conv_out         => conv1_out,
            valid_out        => conv1_valid_out,
            ready_out        => open,
            -- Backward pass (unused)
            backward_trigger     => '0',
            grad_output_vector   => (others => '0'),
            grad_output_valid    => '0',
            grad_input_vector    => open,
            grad_input_valid     => open,
            grad_weight_valid    => open,
            grad_weight_data     => open,
            grad_weight_out_addr => open,
            grad_weight_in_addr  => open,
            grad_weight_pos_addr => open,
            grad_bias_vector     => open,
            grad_bias_valid      => open,
            backward_ready       => open
        );

    -- ReLU1: 8 channels
    relu1_inst: entity work.relu_simple
        generic map(
            NUM_CHANNELS => CONV1_OUTPUT_CH,
            DATA_WIDTH   => DATA_WIDTH,
            FRAC_BITS    => FRAC_BITS
        )
        port map(
            clk               => clk,
            rst               => rst,
            data_in           => conv1_out,
            valid_in          => conv1_valid_out,
            data_out          => relu1_out,
            valid_out         => relu1_valid_out,
            grad_output_data  => (others => '0'),
            grad_output_valid => '0',
            grad_input_data   => open,
            grad_input_valid  => open
        );

    -- Pulse filter: convert potential multi-cycle valid to single pulse
    pulse_filter1: entity work.valid_pulse_filter
        port map(
            clk       => clk,
            rst       => rst,
            valid_in  => relu1_valid_out,
            valid_out => relu1_valid_filtered
        );

    -- Conv2: 8→16 channels, kernel=3
    conv2_inst: entity work.conv1d_multichannel_mux_v1_trainable
        generic map(
            INPUT_WIDTH           => DATA_WIDTH,
            KERNEL_WIDTH          => WEIGHT_WIDTH,
            OUTPUT_WIDTH          => DATA_WIDTH,
            ACCUM_WIDTH           => ACCUM_WIDTH,
            INPUT_A_FRAC_BITS     => FRAC_BITS,
            INPUT_B_FRAC_BITS     => FRAC_BITS,
            OUTPUT_FRAC_BITS      => FRAC_BITS,
            KERNEL_SIZE           => CONV2_KERNEL_SIZE,
            INPUT_CHANNELS        => CONV1_OUTPUT_CH,
            OUTPUT_CHANNELS       => CONV2_OUTPUT_CH,
            NUM_MAC_UNITS         => NUM_MAC_UNITS_CONV2,
            INPUT_CH_ADDR_WIDTH   => clog2(CONV1_OUTPUT_CH),
            OUTPUT_CH_ADDR_WIDTH  => clog2(CONV2_OUTPUT_CH),
            KERNEL_POS_ADDR_WIDTH => clog2(CONV2_KERNEL_SIZE),
            ENABLE_BACKWARD_G     => false,
            DEBUG_G               => false
        )
        port map(
            clk              => clk,
            rst              => rst,
            data_in          => relu1_out,
            valid_in         => conv2_valid_gated,
            kernel_coeff     => conv2_kernel_data,
            kernel_we        => conv2_kernel_we,
            output_ch_addr   => conv2_output_ch_addr,
            input_ch_addr    => conv2_input_ch_addr,
            kernel_pos_addr  => conv2_kernel_pos_addr,
            conv_out         => conv2_out,
            valid_out        => conv2_valid_out,
            ready_out        => open,
            -- Backward pass (unused)
            backward_trigger     => '0',
            grad_output_vector   => (others => '0'),
            grad_output_valid    => '0',
            grad_input_vector    => open,
            grad_input_valid     => open,
            grad_weight_valid    => open,
            grad_weight_data     => open,
            grad_weight_out_addr => open,
            grad_weight_in_addr  => open,
            grad_weight_pos_addr => open,
            grad_bias_vector     => open,
            grad_bias_valid      => open,
            backward_ready       => open
        );

    -- ReLU2: 16 channels
    relu2_inst: entity work.relu_simple
        generic map(
            NUM_CHANNELS => CONV2_OUTPUT_CH,
            DATA_WIDTH   => DATA_WIDTH,
            FRAC_BITS    => FRAC_BITS
        )
        port map(
            clk               => clk,
            rst               => rst,
            data_in           => conv2_out,
            valid_in          => conv2_valid_out,
            data_out          => relu2_out,
            valid_out         => relu2_valid_out,
            grad_output_data  => (others => '0'),
            grad_output_valid => '0',
            grad_input_data   => open,
            grad_input_valid  => open
        );

    -- Linear: 16→1
    linear_inst: entity work.linear_layer
        generic map(
            INPUT_SIZE       => CONV2_OUTPUT_CH,
            OUTPUT_SIZE      => LINEAR_OUTPUT,
            INPUT_WIDTH      => DATA_WIDTH,
            WEIGHT_WIDTH     => WEIGHT_WIDTH,
            OUTPUT_WIDTH     => DATA_WIDTH,
            ACCUM_WIDTH      => ACCUM_WIDTH,
            INPUT_FRAC_BITS  => FRAC_BITS,
            WEIGHT_FRAC_BITS => FRAC_BITS,
            OUTPUT_FRAC_BITS => FRAC_BITS,
            ENABLE_BACKWARD_G => false
        )
        port map(
            clk              => clk,
            rst              => rst,
            input_vector     => linear_input_data,
            input_valid      => linear_input_valid,
            weight_we        => linear_weight_we,
            weight_data      => linear_weight_data,
            weight_out_addr  => linear_weight_out_addr,
            weight_in_addr   => linear_weight_in_addr,
            weight_re        => '0',
            weight_rd_data   => open,
            weight_rd_out_addr => (others => '0'),
            weight_rd_in_addr  => (others => '0'),
            bias_we          => linear_bias_we,
            bias_data        => linear_bias_data,
            bias_out_addr    => linear_bias_out_addr,
            bias_re          => '0',
            bias_rd_data     => open,
            bias_rd_out_addr => (others => '0'),
            output_vector    => linear_out,
            output_valid     => linear_out_valid,
            ready            => open,
            -- Backward pass (unused)
            backward_trigger     => '0',
            grad_output_vector   => (others => '0'),
            grad_output_valid    => '0',
            grad_input_vector    => open,
            grad_input_valid     => open,
            grad_weight_valid    => open,
            grad_weight_data     => open,
            grad_weight_out_addr => open,
            grad_weight_in_addr  => open,
            grad_bias_vector     => open,
            grad_bias_valid      => open,
            backward_ready       => open
        );

    -- =========================================================================
    -- Main FSM
    -- =========================================================================
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state             <= IDLE;
                sample_counter    <= 0;
                conv1_data_in     <= (others => '0');
                conv1_valid_in    <= '0';
                conv1_out_count   <= 0;
                conv2_out_count   <= 0;
                conv1_gated_count <= 0;
                linear_input_data  <= (others => '0');
                linear_input_valid <= '0';
                latched_prediction <= (others => '0');
                done              <= '0';
                ready             <= '1';
            else
                -- Defaults
                conv1_valid_in    <= '0';
                linear_input_valid <= '0';
                done              <= '0';

                -- Count conv1 outputs (single-cycle valid pulse, capped)
                if conv1_valid_out = '1' and conv1_out_count < 255 then
                    conv1_out_count <= conv1_out_count + 1;
                end if;

                -- Count gated conv1 outputs (what actually reaches conv2)
                if conv2_valid_gated = '1' and conv1_gated_count < 255 then
                    conv1_gated_count <= conv1_gated_count + 1;
                end if;

                -- Count conv2 outputs (single-cycle valid pulse, capped)
                if conv2_valid_out = '1' and conv2_out_count < 255 then
                    conv2_out_count <= conv2_out_count + 1;
                end if;

                case state is

                    when IDLE =>
                        ready <= '1';
                        if start = '1' then
                            state             <= FORWARD_CONV1;
                            sample_counter    <= 0;
                            conv1_out_count   <= 0;
                            conv2_out_count   <= 0;
                            conv1_gated_count <= 0;
                            ready             <= '0';
                        end if;

                    when FORWARD_CONV1 =>
                        -- Stream samples to Conv1
                        if sample_valid = '1' and sample_counter < INPUT_LENGTH then
                            conv1_data_in  <= sample_data;
                            conv1_valid_in <= '1';
                            sample_counter <= sample_counter + 1;
                        end if;

                        -- Conv1→ReLU1→Conv2 pipeline runs automatically via wiring
                        -- Wait until all samples sent AND conv2 has produced its last output
                        if conv2_out_count = CONV2_OUTPUT_LENGTH then
                            -- Latch last ReLU2 output for linear
                            linear_input_data  <= relu2_out;
                            linear_input_valid <= '1';
                            state <= FORWARD_LINEAR;
                        end if;

                    when WAIT_CONV2 =>
                        -- All samples sent, wait for conv2 to finish
                        if conv2_out_count = CONV2_OUTPUT_LENGTH then
                            linear_input_data  <= relu2_out;
                            linear_input_valid <= '1';
                            state <= FORWARD_LINEAR;
                        end if;

                    when FORWARD_LINEAR =>
                        linear_input_valid <= '0';
                        if linear_out_valid = '1' then
                            latched_prediction <= linear_out;
                            done  <= '1';
                            state <= DONE_STATE;
                        end if;

                    when DONE_STATE =>
                        done  <= '0';
                        state <= IDLE;

                end case;
            end if;
        end if;
    end process;

    -- Gate conv2 input: only accept first CONV1_OUTPUT_LENGTH outputs from conv1
    conv2_valid_gated <= relu1_valid_filtered when conv1_gated_count < CONV1_OUTPUT_LENGTH else '0';

    -- Output
    prediction <= latched_prediction;

    -- Debug signals
    debug_state           <= std_logic_vector(to_unsigned(state_t'pos(state), 4));
    debug_conv1_valid     <= conv1_valid_out;
    debug_conv2_valid     <= conv2_valid_out;
    debug_linear_valid    <= linear_out_valid;
    debug_conv1_out_count <= std_logic_vector(to_unsigned(conv1_gated_count, 8));
    debug_conv2_out_count <= std_logic_vector(to_unsigned(conv2_out_count, 8));
    debug_sample_counter  <= std_logic_vector(to_unsigned(sample_counter, 8));

end rtl;
