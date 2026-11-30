# Built inside the guest, where ROCm and liburing are installed.
ROCM     ?= $(shell ls -d /opt/rocm/core-* 2>/dev/null | sort -V | tail -1)
CXX      := $(ROCM)/bin/hipcc
CXXFLAGS ?= -O2 -std=c++17 -Wall
BUILD    ?= build

# rdma-core, where it is installed from source.
RDMA     ?= /usr/local

all: $(BUILD)/kv_exporter $(BUILD)/kv_io $(BUILD)/kv_rdma $(BUILD)/libkvsgl_ring.so

$(BUILD):
	mkdir -p $@

$(BUILD)/kv_exporter: kv_exporter.cpp kvsgl.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(ROCM)/include $< -L$(ROCM)/lib -Wl,-rpath,$(ROCM)/lib -lhsa-runtime64 -o $@

$(BUILD)/kv_io: kv_io.cpp kvsgl.h | $(BUILD)
	g++ $(CXXFLAGS) $< -luring -o $@

$(BUILD)/kv_rdma: kv_rdma.cpp kvsgl.h | $(BUILD)
	g++ $(CXXFLAGS) -I$(RDMA)/include $< -L$(RDMA)/lib -Wl,-rpath,$(RDMA)/lib -libverbs -o $@

$(BUILD)/libkvsgl_ring.so: lmcache/kvsgl_ring.c | $(BUILD)
	gcc -O2 -Wall -shared -fPIC $< -luring -o $@

clean:
	$(RM) -r $(BUILD)

.PHONY: all clean
