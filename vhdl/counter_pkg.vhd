-- Counter Package
-- Provides clog2 function used by multiple components
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.math_real.all;

package counter_pkg is
  function clog2(n : positive) return positive;
end package;

package body counter_pkg is
    function clog2(n : positive) return positive is
    begin
        if n = 1 then
            return 1;
        else
            return positive(ceil(log2(real(n))));
        end if;
    end function;
end package body;
