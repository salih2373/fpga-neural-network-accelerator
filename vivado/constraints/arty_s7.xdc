################################################################################
## Arty S7-50 Constraints for ECG CNN Classifier
##
## Board: Digilent Arty S7-50 (Spartan-7 XC7S50)
## Design: arty_s7_ecg_wrapper
##
## Pin mappings for:
##   - CLK100MHZ: 100MHz board clock
##   - btn[3:0]: 4 push buttons
##   - sw[3:0]: 4 slide switches
##   - led[3:0]: 4 LEDs
##
## Author: Salih (Master's Thesis)
## Date: 2026-02-05
################################################################################

################################################################################
## Clock Signal
################################################################################

# 100MHz board clock
set_property -dict { PACKAGE_PIN R2 IOSTANDARD LVCMOS33 } [get_ports { CLK100MHZ }];
create_clock -period 10.000 -name sys_clk_pin -waveform {0.000 5.000} -add [get_ports CLK100MHZ];

################################################################################
## Buttons
################################################################################

# btn[0] - Reset
set_property -dict { PACKAGE_PIN G15 IOSTANDARD LVCMOS33 } [get_ports { btn[0] }];

# btn[1] - Start inference
set_property -dict { PACKAGE_PIN K16 IOSTANDARD LVCMOS33 } [get_ports { btn[1] }];

# btn[2] - Previous sample
set_property -dict { PACKAGE_PIN J16 IOSTANDARD LVCMOS33 } [get_ports { btn[2] }];

# btn[3] - Next sample
set_property -dict { PACKAGE_PIN H13 IOSTANDARD LVCMOS33 } [get_ports { btn[3] }];

################################################################################
## Switches
################################################################################

# sw[0] - Sample selector bit 0
set_property -dict { PACKAGE_PIN H14 IOSTANDARD LVCMOS33 } [get_ports { sw[0] }];

# sw[1] - Sample selector bit 1
set_property -dict { PACKAGE_PIN H18 IOSTANDARD LVCMOS33 } [get_ports { sw[1] }];

# sw[2] - (Unused)
set_property -dict { PACKAGE_PIN G18 IOSTANDARD LVCMOS33 } [get_ports { sw[2] }];

# sw[3] - Direct select enable
set_property -dict { PACKAGE_PIN M5  IOSTANDARD LVCMOS33 } [get_ports { sw[3] }];

################################################################################
## LEDs
################################################################################

# led[0] - Classification result (0=Normal, 1=Abnormal)
set_property -dict { PACKAGE_PIN E18 IOSTANDARD LVCMOS33 } [get_ports { led[0] }];

# led[1] - Busy indicator
set_property -dict { PACKAGE_PIN F13 IOSTANDARD LVCMOS33 } [get_ports { led[1] }];

# led[2] - Ready indicator
set_property -dict { PACKAGE_PIN E13 IOSTANDARD LVCMOS33 } [get_ports { led[2] }];

# led[3] - Error indicator (reserved)
set_property -dict { PACKAGE_PIN H15 IOSTANDARD LVCMOS33 } [get_ports { led[3] }];

################################################################################
## Timing Constraints
################################################################################

# 50MHz generated clock from toggle flip-flop divider
# clk_div_reg in VHDL becomes clk_div_reg_reg in Vivado synthesis
create_generated_clock -name clk_50mhz -source [get_ports CLK100MHZ] -divide_by 2 [get_pins clk_div_reg_reg/Q]

# False paths (asynchronous inputs — buttons/switches are not synchronous to any clock)
set_false_path -from [get_ports {btn[*]}] -to [all_registers]
set_false_path -from [get_ports {sw[*]}] -to [all_registers]

# LEDs are slow — no tight timing needed
set_false_path -to [get_ports {led[*]}]

################################################################################
## Configuration Options
################################################################################

# Configuration voltage
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

# Bitstream options
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.CONFIGRATE 33 [current_design]
set_property CONFIG_MODE SPIx4 [current_design]
