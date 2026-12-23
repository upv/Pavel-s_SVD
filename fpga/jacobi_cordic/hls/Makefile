# Host C simulation of the HLS top with g++ (no Vitis): top.cpp + tb.cpp against the svdlab model.
# HLS_INCLUDE: directory with ap_fixed.h (github.com/Xilinx/HLS_arbitrary_Precision_Types/include).
HLS_INCLUDE ?= $(HOME)/.cache/svdlab/hls_apt/include

host-csim: tb_in.txt
	g++ -O2 -std=c++14 -w -Ihost_stubs -I$(HLS_INCLUDE) top.cpp tb.cpp -o csim_host
	./csim_host

tb_in.txt: gen_tb.py ../jacobi_cordic.hpp ../model.cpp
	python3 gen_tb.py 64

clean:
	rm -f csim_host tb_in.txt tb_ref.txt
	rm -rf svd_hls

.PHONY: host-csim clean
