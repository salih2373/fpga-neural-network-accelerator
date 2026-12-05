----------------------------------------------------------------------------------
-- Elastic Buffer Component
-- Handles data rate adaptation between pipeline stages with different throughput
-- Supports configurable input/output widths for flexible data flow management
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity elastic_buffer is
    generic(
        NUM_VALUES_IN  : positive;  -- Number of values consumed per input transaction
        NUM_VALUES_OUT : positive;  -- Number of values produced per output transaction
        BITWIDTH       : positive   -- Width of each data value in bits
    );
    Port (
        clk : in std_logic;
        rst : in std_logic;

        -- Input interface
        valid_in : in std_logic;
        d_in     : in std_logic_vector(NUM_VALUES_IN*BITWIDTH-1 downto 0);
        ready_in : out std_logic;

        -- Output interface
        valid_out : out std_logic;
        d_out     : out std_logic_vector(NUM_VALUES_OUT*BITWIDTH-1 downto 0);
        ready_out : in std_logic
    );
end elastic_buffer;

architecture behavioral of elastic_buffer is
    -- Buffer size calculation function
    function maximum(a, b : integer) return integer is
    begin
        if a > b then return a; else return b; end if;
    end function;

    -- Calculate buffer size to handle rate mismatches
    constant BUFFER_SIZE : integer := maximum(NUM_VALUES_IN, NUM_VALUES_OUT) + abs(NUM_VALUES_IN - NUM_VALUES_OUT);

    -- Internal buffer storage
    signal buffer_mem : std_logic_vector(BUFFER_SIZE*BITWIDTH-1 downto 0) := (others => '0');
    signal data_count : integer range 0 to BUFFER_SIZE := 0; -- Number of values currently in buffer

    -- Flow control signals
    signal ready_in_internal  : std_logic;
    signal valid_out_internal : std_logic;

begin
    -- Output assignments
    ready_in  <= ready_in_internal;
    valid_out <= valid_out_internal;

    -- Flow control logic
    ready_in_internal  <= '1' when data_count + NUM_VALUES_IN <= BUFFER_SIZE else '0';
    valid_out_internal <= '1' when data_count >= NUM_VALUES_OUT else '0';

    -- Buffer output assignment
    d_out <= buffer_mem(NUM_VALUES_OUT*BITWIDTH-1 downto 0);

    -- Main buffer control process
    process(clk, rst)
        variable will_receive : std_logic;
        variable will_send    : std_logic;
    begin
        if rst = '1' then
            data_count <= 0;
            buffer_mem <= (others => '0');

        elsif rising_edge(clk) then
            -- Determine operations for this cycle
            will_receive := '0';
            will_send    := '0';

            if valid_in = '1' and ready_in_internal = '1' then
                will_receive := '1';
            end if;

            if valid_out_internal = '1' and ready_out = '1' then
                will_send := '1';
            end if;

            -- Execute buffer operations
            if will_receive = '1' and will_send = '0' then
                -- Only receive: add new data to buffer
                buffer_mem(data_count*BITWIDTH + NUM_VALUES_IN*BITWIDTH - 1 downto data_count*BITWIDTH) <= d_in;
                data_count <= data_count + NUM_VALUES_IN;

            elsif will_receive = '0' and will_send = '1' then
                -- Only send: shift buffer contents down
                buffer_mem(BUFFER_SIZE*BITWIDTH - NUM_VALUES_OUT*BITWIDTH - 1 downto 0) <=
                    buffer_mem(BUFFER_SIZE*BITWIDTH - 1 downto NUM_VALUES_OUT*BITWIDTH);
                data_count <= data_count - NUM_VALUES_OUT;

            elsif will_receive = '1' and will_send = '1' then
                -- Both operations: add new data and shift
                -- First add new data at current position
                buffer_mem(data_count*BITWIDTH + NUM_VALUES_IN*BITWIDTH - 1 downto data_count*BITWIDTH) <= d_in;
                -- Then shift everything down
                for i in 0 to BUFFER_SIZE - NUM_VALUES_OUT - 1 loop
                    buffer_mem((i)*BITWIDTH + BITWIDTH - 1 downto (i)*BITWIDTH) <=
                        buffer_mem((i + NUM_VALUES_OUT)*BITWIDTH + BITWIDTH - 1 downto (i + NUM_VALUES_OUT)*BITWIDTH);
                end loop;
                data_count <= data_count + NUM_VALUES_IN - NUM_VALUES_OUT;
            end if;
        end if;
    end process;

end behavioral;