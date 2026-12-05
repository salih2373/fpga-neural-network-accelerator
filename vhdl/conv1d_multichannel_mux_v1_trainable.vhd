-- ============================================================================
-- conv1d_multichannel_mux_v1_trainable.vhd
-- ----------------------------------------------------------------------------
-- Time-multiplexed 1D convolution with BACKWARD PASS support for training.
--
-- Based on conv1d_multichannel_multiplexed_v1.vhd (forward-only version)
-- Extended with backpropagation capability for on-chip training.
--
-- Backward Pass Computation (single window):
--   grad_window[k][in_ch] = Σ(grad_output[out_ch] × W[out_ch][in_ch][k])
--   grad_weight[out_ch][in_ch][k] = grad_output[out_ch] × saved_window[k][in_ch]
--   grad_bias[out_ch] = grad_output[out_ch]
--
-- Resource Strategy: Time-Multiplexed (Option B)
--   - Reuse existing NUM_MAC_UNITS for backward grad_input computation
--   - Need (INPUT_CHANNELS × KERNEL_SIZE) / NUM_MAC_UNITS time slots
--   - Combinational multipliers for grad_weight (like linear_layer.vhd)
--   - Passthrough for grad_bias
--
-- ============================================================================

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity conv1d_multichannel_mux_v1_trainable is
    generic(
        -- Data precision
        INPUT_WIDTH      : integer := 16;
        KERNEL_WIDTH     : integer := 16;
        OUTPUT_WIDTH     : integer := 16;
        ACCUM_WIDTH      : integer := 32;

        -- Fixed-point format (Q8.8 default for training)
        INPUT_A_FRAC_BITS : integer := 8;
        INPUT_B_FRAC_BITS : integer := 8;
        OUTPUT_FRAC_BITS  : integer := 8;

        -- CNN configuration
        KERNEL_SIZE     : integer := 3;
        INPUT_CHANNELS  : integer := 2;
        OUTPUT_CHANNELS : integer := 5;

        -- Time-multiplexing
        NUM_MAC_UNITS   : integer := 2;

        -- Address widths (log2)
        INPUT_CH_ADDR_WIDTH   : integer := 2;
        OUTPUT_CH_ADDR_WIDTH  : integer := 3;
        KERNEL_POS_ADDR_WIDTH : integer := 2;

        -- Backward pass configuration
        ENABLE_BACKWARD_G : boolean := true;

        -- Debug toggle
        DEBUG_G : boolean := false
    );
    port(
        clk          : in  std_logic;
        rst          : in  std_logic;

        -- =====================
        -- FORWARD PASS INTERFACE
        -- =====================

        -- Input samples (all input channels concatenated)
        data_in      : in  std_logic_vector(INPUT_CHANNELS*INPUT_WIDTH-1 downto 0);
        valid_in     : in  std_logic;

        -- Kernel coefficient loading
        kernel_coeff    : in  std_logic_vector(KERNEL_WIDTH-1 downto 0);
        kernel_we       : in  std_logic;
        output_ch_addr  : in  std_logic_vector(OUTPUT_CH_ADDR_WIDTH-1 downto 0);
        input_ch_addr   : in  std_logic_vector(INPUT_CH_ADDR_WIDTH-1 downto 0);
        kernel_pos_addr : in  std_logic_vector(KERNEL_POS_ADDR_WIDTH-1 downto 0);

        -- Outputs (all output channels concatenated)
        conv_out     : out std_logic_vector(OUTPUT_CHANNELS*OUTPUT_WIDTH-1 downto 0);
        valid_out    : out std_logic;
        ready_out    : out std_logic;

        -- =====================
        -- BACKWARD PASS INTERFACE
        -- =====================

        -- Backward pass control
        backward_trigger     : in  std_logic;
        grad_output_vector   : in  std_logic_vector(OUTPUT_CHANNELS*OUTPUT_WIDTH-1 downto 0);
        grad_output_valid    : in  std_logic;

        -- Gradient w.r.t. input window (for previous layer)
        -- Dimensions: INPUT_CHANNELS × KERNEL_SIZE values
        grad_input_vector    : out std_logic_vector(INPUT_CHANNELS*KERNEL_SIZE*OUTPUT_WIDTH-1 downto 0);
        grad_input_valid     : out std_logic;

        -- Gradient w.r.t. weights (streamed, for optimizer)
        grad_weight_valid    : out std_logic;
        grad_weight_data     : out std_logic_vector(OUTPUT_WIDTH-1 downto 0);
        grad_weight_out_addr : out std_logic_vector(OUTPUT_CH_ADDR_WIDTH-1 downto 0);
        grad_weight_in_addr  : out std_logic_vector(INPUT_CH_ADDR_WIDTH-1 downto 0);
        grad_weight_pos_addr : out std_logic_vector(KERNEL_POS_ADDR_WIDTH-1 downto 0);

        -- Gradient w.r.t. bias (for optimizer)
        grad_bias_vector     : out std_logic_vector(OUTPUT_CHANNELS*OUTPUT_WIDTH-1 downto 0);
        grad_bias_valid      : out std_logic;

        -- Status
        backward_ready       : out std_logic
    );
end conv1d_multichannel_mux_v1_trainable;

architecture behavioral of conv1d_multichannel_mux_v1_trainable is

    -- =========================
    -- Constants for backward pass
    -- =========================
    constant GRAD_INPUT_SIZE : integer := INPUT_CHANNELS * KERNEL_SIZE;
    constant NUM_BWD_SLOTS   : integer := (GRAD_INPUT_SIZE + NUM_MAC_UNITS - 1) / NUM_MAC_UNITS;

    -- =========================
    -- Types & signal arrays
    -- =========================

    -- Extracted input channels
    type input_data_array_t is array(0 to INPUT_CHANNELS-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal input_data : input_data_array_t;

    -- Shift registers per input channel (to form sliding window)
    type shift_reg_array_t is array(0 to INPUT_CHANNELS-1) of
        std_logic_vector(KERNEL_SIZE*INPUT_WIDTH-1 downto 0);
    signal shift_reg_outputs : shift_reg_array_t;
    signal shift_reg_valids  : std_logic_vector(INPUT_CHANNELS-1 downto 0);
    signal shift_reg_enable  : std_logic;

    -- Window ready (stable for 2 cycles)
    signal window_full    : std_logic;
    signal window_full_d1 : std_logic := '0';

    -- 2D window: [in_ch][kernel_pos]
    type window_2d_array_t is array(0 to INPUT_CHANNELS-1, 0 to KERNEL_SIZE-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    signal window_data : window_2d_array_t;

    -- Saved window data for backward pass
    signal saved_window_data : window_2d_array_t;

    -- 3D kernel store: [out_ch][in_ch][kernel_pos]
    type kernel_3d_array_t is array(0 to OUTPUT_CHANNELS-1, 0 to INPUT_CHANNELS-1, 0 to KERNEL_SIZE-1) of
        std_logic_vector(KERNEL_WIDTH-1 downto 0);
    signal kernel_coeffs : kernel_3d_array_t := (others => (others => (others => (others => '0'))));

    -- Limited MAC arrays
    type mac_result_array_t is array(0 to NUM_MAC_UNITS-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    type mac_input_array_t is array(0 to NUM_MAC_UNITS-1) of
        std_logic_vector(INPUT_WIDTH-1 downto 0);
    type mac_kernel_array_t is array(0 to NUM_MAC_UNITS-1) of
        std_logic_vector(KERNEL_WIDTH-1 downto 0);

    signal mac_results   : mac_result_array_t;
    signal mac_clears    : std_logic_vector(NUM_MAC_UNITS-1 downto 0);
    signal mac_valids    : std_logic_vector(NUM_MAC_UNITS-1 downto 0);
    signal mac_a_inputs  : mac_input_array_t;
    signal mac_b_inputs  : mac_kernel_array_t;

    -- Per-slot MAC activity mask
    signal mac_active    : std_logic_vector(NUM_MAC_UNITS-1 downto 0) := (others => '0');

    -- Final results per output channel
    type output_results_array_t is array(0 to OUTPUT_CHANNELS-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal final_results : output_results_array_t := (others => (others => '0'));

    -- Which output channel each MAC currently serves
    type channel_assignment_t is array(0 to NUM_MAC_UNITS-1) of integer range 0 to OUTPUT_CHANNELS-1;
    signal current_channels : channel_assignment_t := (others => 0);

    -- =========================
    -- Backward pass types and signals
    -- =========================

    -- Backward MAC input types (wider for grad_output × weight)
    type bwd_mac_a_array_t is array(0 to NUM_MAC_UNITS-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    type bwd_mac_b_array_t is array(0 to NUM_MAC_UNITS-1) of
        std_logic_vector(KERNEL_WIDTH-1 downto 0);

    signal bwd_mac_a_inputs : bwd_mac_a_array_t;
    signal bwd_mac_b_inputs : bwd_mac_b_array_t;
    signal bwd_mac_results  : mac_result_array_t;
    signal bwd_mac_clears   : std_logic_vector(NUM_MAC_UNITS-1 downto 0);
    signal bwd_mac_valids   : std_logic_vector(NUM_MAC_UNITS-1 downto 0);
    signal bwd_mac_active   : std_logic_vector(NUM_MAC_UNITS-1 downto 0) := (others => '0');

    -- Grad output storage
    type grad_output_array_t is array(0 to OUTPUT_CHANNELS-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_outputs : grad_output_array_t;

    -- Grad input storage (flattened: in_ch * KERNEL_SIZE)
    type grad_input_array_t is array(0 to GRAD_INPUT_SIZE-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_inputs : grad_input_array_t := (others => (others => '0'));

    -- Which grad_input element each MAC is computing
    type bwd_assignment_t is array(0 to NUM_MAC_UNITS-1) of integer range 0 to GRAD_INPUT_SIZE-1;
    signal bwd_current_elements : bwd_assignment_t := (others => 0);

    -- Grad weight storage (for combinational computation)
    type grad_weight_3d_t is array(0 to OUTPUT_CHANNELS-1, 0 to INPUT_CHANNELS-1, 0 to KERNEL_SIZE-1) of
        std_logic_vector(OUTPUT_WIDTH-1 downto 0);
    signal grad_weights : grad_weight_3d_t;

    -- Weight gradient streaming indices
    signal grad_weight_out_idx : integer range 0 to OUTPUT_CHANNELS := 0;
    signal grad_weight_in_idx  : integer range 0 to INPUT_CHANNELS := 0;
    signal grad_weight_pos_idx : integer range 0 to KERNEL_SIZE := 0;

    -- Saturation constants
    constant MAX_GRAD : signed(OUTPUT_WIDTH-1 downto 0) := to_signed(2**(OUTPUT_WIDTH-1) - 1, OUTPUT_WIDTH);
    constant MIN_GRAD : signed(OUTPUT_WIDTH-1 downto 0) := to_signed(-2**(OUTPUT_WIDTH-1), OUTPUT_WIDTH);

    -- FSM control (extended for backward pass)
    type state_t is (
        -- Forward pass states
        IDLE, LOAD_WINDOW,
        PREPARE_SLOT, ARM_SLOT, PROCESSING,
        TIME_MULTIPLEX, LATCH_RESULT, OUTPUT_READY,
        -- Backward pass states
        BWD_PREPARE_SLOT, BWD_ARM_SLOT, BWD_GRAD_INPUT,
        BWD_LATCH, BWD_TIME_MULTIPLEX, BWD_GRAD_WEIGHT, BWD_DONE
    );
    signal state : state_t := IDLE;

    signal input_ch_index : integer range 0 to INPUT_CHANNELS := 0;
    signal kernel_index   : integer range 0 to KERNEL_SIZE := 0;
    signal time_slot      : integer range 0 to ((OUTPUT_CHANNELS + NUM_MAC_UNITS - 1) / NUM_MAC_UNITS) := 0;
    signal wait_cycles    : integer := 0;

    signal result_valid   : std_logic := '0';

    -- Backward pass counters
    signal bwd_out_ch_counter : integer range 0 to OUTPUT_CHANNELS+2 := 0;
    signal bwd_time_slot      : integer range 0 to NUM_BWD_SLOTS := 0;

    -- Internal status signals
    signal internal_backward_ready : std_logic := '0';
    signal internal_grad_input_valid : std_logic := '0';
    signal internal_grad_bias_valid : std_logic := '0';
    signal internal_grad_weight_valid : std_logic := '0';

    -- Mode selection for MAC inputs
    signal backward_mode : std_logic := '0';

begin
    -- =========================
    -- Input extraction
    -- =========================
    gen_input_extract: for i in 0 to INPUT_CHANNELS-1 generate
        input_data(i) <= data_in((i+1)*INPUT_WIDTH-1 downto i*INPUT_WIDTH);
    end generate;

    -- =========================
    -- Shift registers (windows)
    -- =========================
    gen_shift_regs: for i in 0 to INPUT_CHANNELS-1 generate
        shift_reg_inst: entity work.shift_register
            generic map(
                DATA_WIDTH => INPUT_WIDTH,
                NUM_POINTS => KERNEL_SIZE
            )
            port map(
                clk       => clk,
                rst       => rst,
                d_in      => input_data(i),
                d_out     => shift_reg_outputs(i),
                valid_in  => shift_reg_enable,
                valid_out => shift_reg_valids(i)
            );
    end generate;

    -- Map SR output (oldest..newest) into window_data(ch, pos)
    gen_window_extract: for ch in 0 to INPUT_CHANNELS-1 generate
        gen_window_positions: for pos in 0 to KERNEL_SIZE-1 generate
            window_data(ch, pos) <=
                shift_reg_outputs(ch)((KERNEL_SIZE - pos)*INPUT_WIDTH - 1 downto (KERNEL_SIZE - pos - 1)*INPUT_WIDTH);
        end generate;
    end generate;

    -- Window ready when all SRs valid (and held for 2 cycles)
    window_full <= '1' when shift_reg_valids = (shift_reg_valids'range => '1') else '0';

    -- =========================
    -- Quantized MACs (shared for forward and backward)
    -- =========================
    gen_mac_units: for mac_id in 0 to NUM_MAC_UNITS-1 generate
        mac_inst: entity work.quantized_mac
            generic map(
                INPUT_A_WIDTH     => INPUT_WIDTH,
                INPUT_B_WIDTH     => KERNEL_WIDTH,
                ACCUM_WIDTH       => ACCUM_WIDTH,
                OUTPUT_WIDTH      => OUTPUT_WIDTH,
                INPUT_A_FRAC_BITS => INPUT_A_FRAC_BITS,
                INPUT_B_FRAC_BITS => INPUT_B_FRAC_BITS,
                OUTPUT_FRAC_BITS  => OUTPUT_FRAC_BITS
            )
            port map(
                clk        => clk,
                rst        => rst,
                clear_acc  => mac_clears(mac_id),
                operand_a  => mac_a_inputs(mac_id),
                operand_b  => mac_b_inputs(mac_id),
                valid_in   => mac_valids(mac_id),
                mac_result => mac_results(mac_id),
                overflow   => open,
                ready      => open
            );
    end generate;

    -- =========================
    -- Backward pass MACs (dedicated for grad_input - uses OUTPUT_WIDTH inputs)
    -- =========================
    gen_bwd_mac_units: if ENABLE_BACKWARD_G generate
        gen_bwd_macs: for mac_id in 0 to NUM_MAC_UNITS-1 generate
            bwd_mac_inst: entity work.quantized_mac
                generic map(
                    INPUT_A_WIDTH     => OUTPUT_WIDTH,  -- grad_output width
                    INPUT_B_WIDTH     => KERNEL_WIDTH,  -- weight width
                    ACCUM_WIDTH       => ACCUM_WIDTH,
                    OUTPUT_WIDTH      => OUTPUT_WIDTH,
                    INPUT_A_FRAC_BITS => OUTPUT_FRAC_BITS,
                    INPUT_B_FRAC_BITS => INPUT_B_FRAC_BITS,
                    OUTPUT_FRAC_BITS  => OUTPUT_FRAC_BITS
                )
                port map(
                    clk        => clk,
                    rst        => rst,
                    clear_acc  => bwd_mac_clears(mac_id),
                    operand_a  => bwd_mac_a_inputs(mac_id),
                    operand_b  => bwd_mac_b_inputs(mac_id),
                    valid_in   => bwd_mac_valids(mac_id),
                    mac_result => bwd_mac_results(mac_id),
                    overflow   => open,
                    ready      => open
                );
        end generate;
    end generate;

    -- =========================
    -- Kernel storage (3D)
    -- =========================
    kernel_storage_process : process(clk, rst)
        variable out_ch_int, in_ch_int, kernel_pos_int : integer;
    begin
        if rst = '1' then
            kernel_coeffs <= (others => (others => (others => (others => '0'))));
        elsif rising_edge(clk) then
            if kernel_we = '1' then
                if unsigned(output_ch_addr) < OUTPUT_CHANNELS and
                   unsigned(input_ch_addr)  < INPUT_CHANNELS  and
                   unsigned(kernel_pos_addr) < KERNEL_SIZE then

                    out_ch_int     := to_integer(unsigned(output_ch_addr));
                    in_ch_int      := to_integer(unsigned(input_ch_addr));
                    kernel_pos_int := to_integer(unsigned(kernel_pos_addr));

                    kernel_coeffs(out_ch_int, in_ch_int, kernel_pos_int) <= kernel_coeff;
                end if;
            end if;
        end if;
    end process;

    -- =========================
    -- Grad weight computation (combinational)
    -- =========================
    gen_grad_weights: if ENABLE_BACKWARD_G generate
        grad_weight_compute: process(grad_outputs, saved_window_data)
            variable grad_out_signed : signed(OUTPUT_WIDTH-1 downto 0);
            variable window_signed   : signed(INPUT_WIDTH-1 downto 0);
            variable product         : signed(OUTPUT_WIDTH + INPUT_WIDTH - 1 downto 0);
            variable product_scaled  : signed(OUTPUT_WIDTH + INPUT_WIDTH - 1 downto 0);
            variable grad_result     : signed(OUTPUT_WIDTH-1 downto 0);
        begin
            for out_ch in 0 to OUTPUT_CHANNELS-1 loop
                for in_ch in 0 to INPUT_CHANNELS-1 loop
                    for k in 0 to KERNEL_SIZE-1 loop
                        -- grad_weight[out_ch][in_ch][k] = grad_output[out_ch] × window[k][in_ch]
                        grad_out_signed := signed(grad_outputs(out_ch));
                        window_signed := signed(saved_window_data(in_ch, k));

                        -- Multiply
                        product := grad_out_signed * window_signed;

                        -- Scale: product has (OUTPUT_FRAC_BITS + INPUT_A_FRAC_BITS) fractional bits
                        -- We want OUTPUT_FRAC_BITS, so shift right by INPUT_A_FRAC_BITS
                        product_scaled := shift_right(product, INPUT_A_FRAC_BITS);

                        -- Saturate
                        if product_scaled > resize(MAX_GRAD, product_scaled'length) then
                            grad_result := MAX_GRAD;
                        elsif product_scaled < resize(MIN_GRAD, product_scaled'length) then
                            grad_result := MIN_GRAD;
                        else
                            grad_result := resize(product_scaled, OUTPUT_WIDTH);
                        end if;

                        grad_weights(out_ch, in_ch, k) <= std_logic_vector(grad_result);
                    end loop;
                end loop;
            end loop;
        end process;
    end generate;

    -- =========================
    -- Control FSM
    -- =========================
    control_process : process(clk, rst)
        variable next_channel_assignment : integer;
        variable next_bwd_element : integer;
        variable in_ch_idx, k_idx : integer;
    begin
        if rst = '1' then
            state            <= IDLE;
            input_ch_index   <= 0;
            kernel_index     <= 0;
            time_slot        <= 0;
            wait_cycles      <= 0;
            mac_clears       <= (others => '0');
            mac_valids       <= (others => '0');
            mac_active       <= (others => '0');
            final_results    <= (others => (others => '0'));
            current_channels <= (others => 0);
            result_valid     <= '0';
            window_full_d1   <= '0';
            backward_mode    <= '0';

            -- Backward pass reset
            bwd_mac_clears   <= (others => '0');
            bwd_mac_valids   <= (others => '0');
            bwd_mac_active   <= (others => '0');
            bwd_out_ch_counter <= 0;
            bwd_time_slot    <= 0;
            grad_outputs     <= (others => (others => '0'));
            grad_inputs      <= (others => (others => '0'));
            internal_backward_ready <= '0';
            internal_grad_input_valid <= '0';
            internal_grad_bias_valid <= '0';
            internal_grad_weight_valid <= '0';
            grad_weight_out_idx <= 0;
            grad_weight_in_idx <= 0;
            grad_weight_pos_idx <= 0;

        elsif rising_edge(clk) then
            -- defaults each cycle
            mac_valids     <= (others => '0');
            bwd_mac_valids <= (others => '0');
            window_full_d1 <= window_full;
            internal_grad_weight_valid <= '0';

            case state is

                -- =====================
                -- FORWARD PASS STATES
                -- =====================

                when IDLE =>
                    input_ch_index <= 0;
                    kernel_index   <= 0;
                    time_slot      <= 0;
                    wait_cycles    <= 0;
                    mac_clears     <= (others => '0');
                    mac_active     <= (others => '0');
                    result_valid   <= '0';
                    backward_mode  <= '0';
                    internal_backward_ready <= '0';
                    internal_grad_input_valid <= '0';
                    internal_grad_bias_valid <= '0';

                    if valid_in = '1' then
                        state <= LOAD_WINDOW;
                    end if;

                when LOAD_WINDOW =>
                    if window_full = '1' and window_full_d1 = '1' then
                        -- Save window data for computation and backward pass
                        -- This allows shift register to continue accepting samples during processing
                        for ch in 0 to INPUT_CHANNELS-1 loop
                            for pos in 0 to KERNEL_SIZE-1 loop
                                saved_window_data(ch, pos) <= window_data(ch, pos);
                            end loop;
                        end loop;

                        time_slot      <= 0;
                        input_ch_index <= 0;
                        kernel_index   <= 0;
                        state          <= PREPARE_SLOT;
                    end if;

                when PREPARE_SLOT =>
                    for mac_id in 0 to NUM_MAC_UNITS-1 loop
                        next_channel_assignment := time_slot * NUM_MAC_UNITS + mac_id;

                        if next_channel_assignment < OUTPUT_CHANNELS then
                            current_channels(mac_id) <= next_channel_assignment;
                            mac_active(mac_id)       <= '1';
                            mac_clears(mac_id)       <= '1';
                        else
                            mac_active(mac_id)       <= '0';
                            mac_clears(mac_id)       <= '0';
                        end if;
                    end loop;

                    input_ch_index <= 0;
                    kernel_index   <= 0;
                    state          <= ARM_SLOT;

                when ARM_SLOT =>
                    mac_clears <= (others => '0');
                    state      <= PROCESSING;

                when PROCESSING =>
                    if kernel_index < KERNEL_SIZE then
                        for mac_id in 0 to NUM_MAC_UNITS-1 loop
                            if mac_active(mac_id) = '1' then
                                -- Use saved_window_data so shift register can continue accepting samples
                                mac_a_inputs(mac_id) <= saved_window_data(input_ch_index, kernel_index);
                                mac_b_inputs(mac_id) <= kernel_coeffs(current_channels(mac_id), input_ch_index, kernel_index);
                                mac_valids(mac_id)   <= '1';
                            end if;
                        end loop;

                        kernel_index <= kernel_index + 1;

                    else
                        kernel_index   <= 0;
                        input_ch_index <= input_ch_index + 1;
                        state          <= TIME_MULTIPLEX;
                    end if;

                when TIME_MULTIPLEX =>
                    if input_ch_index >= INPUT_CHANNELS then
                        for mac_id in 0 to NUM_MAC_UNITS-1 loop
                            if mac_active(mac_id) = '1' then
                                final_results(current_channels(mac_id)) <= mac_results(mac_id);
                            end if;
                        end loop;

                        if (time_slot + 1) * NUM_MAC_UNITS >= OUTPUT_CHANNELS then
                            wait_cycles <= 0;
                            state       <= LATCH_RESULT;
                        else
                            time_slot      <= time_slot + 1;
                            input_ch_index <= 0;
                            kernel_index   <= 0;
                            state          <= PREPARE_SLOT;
                        end if;

                    else
                        state <= PROCESSING;
                    end if;

                when LATCH_RESULT =>
                    wait_cycles <= wait_cycles + 1;
                    if wait_cycles >= 2 then
                        result_valid <= '1';
                        wait_cycles  <= 0;
                        state        <= OUTPUT_READY;
                    end if;

                when OUTPUT_READY =>
                    result_valid <= '0';
                    wait_cycles  <= 0;

                    if ENABLE_BACKWARD_G then
                        internal_backward_ready <= '1';
                    end if;

                    -- Priority: backward pass trigger
                    if ENABLE_BACKWARD_G and backward_trigger = '1' and grad_output_valid = '1' then
                        -- Latch grad_output
                        for i in 0 to OUTPUT_CHANNELS-1 loop
                            grad_outputs(i) <= grad_output_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH);
                        end loop;

                        internal_backward_ready <= '0';
                        bwd_time_slot <= 0;
                        bwd_out_ch_counter <= 0;
                        state <= BWD_PREPARE_SLOT;

                    elsif valid_in = '1' or window_full = '1' then
                        -- Continue processing if new data coming OR window still has data
                        -- This enables continuous sliding window convolution
                        internal_backward_ready <= '0';
                        state <= LOAD_WINDOW;
                    elsif ENABLE_BACKWARD_G then
                        -- Stay in OUTPUT_READY waiting for backward trigger
                        state <= OUTPUT_READY;
                    else
                        state <= IDLE;
                    end if;

                -- =====================
                -- BACKWARD PASS STATES
                -- =====================

                when BWD_PREPARE_SLOT =>
                    -- Assign grad_input elements to MACs for this time slot
                    -- grad_input is flattened: element = in_ch * KERNEL_SIZE + k
                    backward_mode <= '1';

                    for mac_id in 0 to NUM_MAC_UNITS-1 loop
                        next_bwd_element := bwd_time_slot * NUM_MAC_UNITS + mac_id;

                        if next_bwd_element < GRAD_INPUT_SIZE then
                            bwd_current_elements(mac_id) <= next_bwd_element;
                            bwd_mac_active(mac_id)       <= '1';
                            bwd_mac_clears(mac_id)       <= '1';
                        else
                            bwd_mac_active(mac_id)       <= '0';
                            bwd_mac_clears(mac_id)       <= '0';
                        end if;
                    end loop;

                    bwd_out_ch_counter <= 0;
                    state <= BWD_ARM_SLOT;

                when BWD_ARM_SLOT =>
                    bwd_mac_clears <= (others => '0');
                    state <= BWD_GRAD_INPUT;

                when BWD_GRAD_INPUT =>
                    -- Compute: grad_input[flat_idx] = Σ(grad_output[out_ch] × W[out_ch][in_ch][k])
                    -- where flat_idx = in_ch * KERNEL_SIZE + k, unfold to get in_ch and k

                    if bwd_out_ch_counter < OUTPUT_CHANNELS then
                        -- Feed grad_output[out_ch] × W[out_ch][in_ch][k] to each active MAC
                        for mac_id in 0 to NUM_MAC_UNITS-1 loop
                            if bwd_mac_active(mac_id) = '1' then
                                -- Unfold flat index to (in_ch, k)
                                in_ch_idx := bwd_current_elements(mac_id) / KERNEL_SIZE;
                                k_idx := bwd_current_elements(mac_id) mod KERNEL_SIZE;

                                bwd_mac_a_inputs(mac_id) <= grad_outputs(bwd_out_ch_counter);
                                bwd_mac_b_inputs(mac_id) <= kernel_coeffs(bwd_out_ch_counter, in_ch_idx, k_idx);
                                bwd_mac_valids(mac_id)   <= '1';
                            end if;
                        end loop;

                        bwd_out_ch_counter <= bwd_out_ch_counter + 1;

                    else
                        -- Finished all output channels for this slot
                        -- Go to LATCH state to wait for MAC pipeline
                        bwd_mac_valids <= (others => '0');
                        wait_cycles <= 0;
                        state <= BWD_LATCH;
                    end if;

                when BWD_LATCH =>
                    -- Wait for backward MAC pipeline to settle (like LATCH_RESULT for forward)
                    bwd_mac_valids <= (others => '0');
                    wait_cycles <= wait_cycles + 1;
                    if wait_cycles >= 2 then
                        wait_cycles <= 0;
                        state <= BWD_TIME_MULTIPLEX;
                    end if;

                when BWD_TIME_MULTIPLEX =>
                    -- Save MAC results to grad_inputs
                    for mac_id in 0 to NUM_MAC_UNITS-1 loop
                        if bwd_mac_active(mac_id) = '1' then
                            grad_inputs(bwd_current_elements(mac_id)) <= bwd_mac_results(mac_id);
                        end if;
                    end loop;

                    if (bwd_time_slot + 1) * NUM_MAC_UNITS >= GRAD_INPUT_SIZE then
                        -- All grad_input computed
                        internal_grad_input_valid <= '1';
                        internal_grad_bias_valid <= '1';
                        grad_weight_out_idx <= 0;
                        grad_weight_in_idx <= 0;
                        grad_weight_pos_idx <= 0;
                        state <= BWD_GRAD_WEIGHT;
                    else
                        -- Next time slot
                        bwd_time_slot <= bwd_time_slot + 1;
                        state <= BWD_PREPARE_SLOT;
                    end if;

                when BWD_GRAD_WEIGHT =>
                    -- Stream out weight gradients one per cycle
                    internal_grad_weight_valid <= '1';
                    grad_weight_data <= grad_weights(grad_weight_out_idx, grad_weight_in_idx, grad_weight_pos_idx);
                    grad_weight_out_addr <= std_logic_vector(to_unsigned(grad_weight_out_idx, OUTPUT_CH_ADDR_WIDTH));
                    grad_weight_in_addr <= std_logic_vector(to_unsigned(grad_weight_in_idx, INPUT_CH_ADDR_WIDTH));
                    grad_weight_pos_addr <= std_logic_vector(to_unsigned(grad_weight_pos_idx, KERNEL_POS_ADDR_WIDTH));

                    -- Increment indices
                    if grad_weight_pos_idx < KERNEL_SIZE - 1 then
                        grad_weight_pos_idx <= grad_weight_pos_idx + 1;
                    else
                        grad_weight_pos_idx <= 0;
                        if grad_weight_in_idx < INPUT_CHANNELS - 1 then
                            grad_weight_in_idx <= grad_weight_in_idx + 1;
                        else
                            grad_weight_in_idx <= 0;
                            if grad_weight_out_idx < OUTPUT_CHANNELS - 1 then
                                grad_weight_out_idx <= grad_weight_out_idx + 1;
                            else
                                -- All gradients streamed
                                state <= BWD_DONE;
                            end if;
                        end if;
                    end if;

                when BWD_DONE =>
                    internal_grad_weight_valid <= '0';
                    internal_backward_ready <= '1';
                    backward_mode <= '0';
                    state <= IDLE;

            end case;
        end if;
    end process;

    -- =========================
    -- Output assignments
    -- =========================

    -- Shift register enable
    -- Enable during all forward pass states to allow continuous streaming
    -- The saved_window_data protects computation from shift register changes
    -- Disable only during backward pass states
    shift_reg_enable <= valid_in when (state = IDLE or state = LOAD_WINDOW or
                                        state = PREPARE_SLOT or state = ARM_SLOT or
                                        state = PROCESSING or state = TIME_MULTIPLEX or
                                        state = LATCH_RESULT or state = OUTPUT_READY) else '0';

    -- Forward pass outputs
    gen_output_concat: for i in 0 to OUTPUT_CHANNELS-1 generate
        conv_out((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= final_results(i);
    end generate;

    valid_out <= result_valid;
    ready_out <= '1' when (state = IDLE or state = LOAD_WINDOW) else '0';

    -- Backward pass outputs
    gen_grad_input_concat: for i in 0 to GRAD_INPUT_SIZE-1 generate
        grad_input_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= grad_inputs(i);
    end generate;

    gen_grad_bias_concat: for i in 0 to OUTPUT_CHANNELS-1 generate
        grad_bias_vector((i+1)*OUTPUT_WIDTH-1 downto i*OUTPUT_WIDTH) <= grad_outputs(i);
    end generate;

    grad_input_valid <= internal_grad_input_valid;
    grad_bias_valid <= internal_grad_bias_valid;
    grad_weight_valid <= internal_grad_weight_valid;
    backward_ready <= internal_backward_ready;

end behavioral;
