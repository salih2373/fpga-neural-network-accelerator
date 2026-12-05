--------------------------------------------------------------------------------
-- Testbench for arty_s7_ecg_wrapper
--
-- Purpose: Debug inference pipeline by simulating btn press and watching
--          waveforms to see which state the FSM gets stuck in.
--
-- How to use in Vivado:
--   1. Add this file to the project as a simulation source
--   2. Set as top simulation module
--   3. Run behavioral simulation for 20000 ns
--   4. Add signals to waveform:
--        - All led, btn signals
--        - uut/state          (wrapper FSM)
--        - uut/cnn_inst/state (CNN FSM)
--        - uut/cnn_done
--        - uut/cnn_start
--        - uut/cnn_sample_valid
--        - uut/cnn_inst/debug_state
--        - uut/cnn_inst/conv_output_count
--        - uut/cnn_inst/sample_counter
--
-- Expected timeline:
--   0 -  200 ns : Reset (btn0=1), weights loading, led(2) goes HIGH
--   200 - 300 ns : IDLE, waiting
--   300 ns       : btn(1) pressed for 20 ns
--   300 - 6000 ns: CNN processing (~543 cycles = 5430 ns at 100 MHz)
--   ~6000 ns     : led(2) back HIGH = inference done, led(0) = result
--------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tb_arty_s7_ecg_wrapper is
end entity;

architecture sim of tb_arty_s7_ecg_wrapper is

    -- DUT interface
    signal CLK100MHZ : std_logic := '0';
    signal btn       : std_logic_vector(3 downto 0) := (others => '0');
    signal sw        : std_logic_vector(3 downto 0) := (others => '0');
    signal led       : std_logic_vector(3 downto 0);

    -- Clock period
    constant CLK_PERIOD : time := 10 ns;  -- 100 MHz

begin

    -- ========================================================================
    -- DUT instantiation
    -- ========================================================================
    uut: entity work.arty_s7_ecg_wrapper
        generic map(
            NUM_MAC_UNITS => 2,
            DATA_WIDTH    => 16,
            FRAC_BITS     => 8
        )
        port map(
            CLK100MHZ => CLK100MHZ,
            btn       => btn,
            sw        => sw,
            led       => led
        );

    -- ========================================================================
    -- Clock generation: 100 MHz
    -- ========================================================================
    CLK100MHZ <= not CLK100MHZ after CLK_PERIOD / 2;

    -- ========================================================================
    -- Stimulus process
    -- ========================================================================
    process
    begin
        -- --------------------------------------------------------------------
        -- Phase 1: Reset via btn(0) for 15 cycles
        -- This forces the wrapper FSM to RESET_STATE and loads weights
        -- --------------------------------------------------------------------
        btn(0) <= '1';
        wait for CLK_PERIOD * 15;
        btn(0) <= '0';

        -- --------------------------------------------------------------------
        -- Phase 2: Wait for weight loading to complete
        -- Wrapper goes RESET_STATE → LOAD_WEIGHTS_CONV (40 cycles) →
        -- LOAD_WEIGHTS_LINEAR (8 cycles) → LOAD_BIAS (1 cycle) → IDLE
        -- Total: ~55 cycles = 550 ns
        -- led(2) will go HIGH when in IDLE
        -- --------------------------------------------------------------------
        wait for CLK_PERIOD * 100;  -- Wait 100 cycles (generous, > 55 needed)

        -- Verify led(2) = '1' (ready) before pressing btn(1)
        -- If led(2) is not '1' here, weight loading is stuck
        assert led(2) = '1'
            report "ERROR: led(2) not HIGH after weight loading - FSM stuck in load state!"
            severity warning;

        -- --------------------------------------------------------------------
        -- Phase 3: Press btn(1) to start inference (2 cycles = 20 ns pulse)
        -- --------------------------------------------------------------------
        btn(1) <= '1';
        wait for CLK_PERIOD * 2;
        btn(1) <= '0';

        -- --------------------------------------------------------------------
        -- Phase 4: Wait for CNN to complete inference
        -- CNN with 2 MACs processes 60 windows with time-multiplexing:
        --   5 wait + 64 samples + ~3700 processing cycles = ~3770 total
        -- Wait 5000 cycles (50000 ns) to be safe
        -- --------------------------------------------------------------------
        wait for CLK_PERIOD * 5000;

        -- Check result
        assert led(1) = '0'
            report "ERROR: led(1) still HIGH after 5000 cycles - CNN never completed!"
            severity error;

        assert led(2) = '1'
            report "ERROR: led(2) not HIGH - wrapper never reached DISPLAY_RESULT/IDLE!"
            severity warning;

        report "Simulation complete. led = " &
               std_logic'image(led(3)) & std_logic'image(led(2)) &
               std_logic'image(led(1)) & std_logic'image(led(0))
            severity note;

        -- Stop simulation
        wait;
    end process;

end architecture;
