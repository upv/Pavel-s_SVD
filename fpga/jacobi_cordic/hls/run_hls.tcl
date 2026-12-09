# vitis_hls -f run_hls.tcl   (Vitis HLS 2026.1; free for the Zynq-7020)
# csim + synthesis report for the 4x4, 18-bit, 4-sweep kernel at 150 MHz.
open_project -reset svd_hls
set_top svd_top
add_files top.cpp
add_files -tb tb.cpp
add_files -tb tb_in.txt
add_files -tb tb_ref.txt
open_solution -reset sol1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 6.667
csim_design
csynth_design
exit
