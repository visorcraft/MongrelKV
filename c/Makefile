# Makefile for mongrelkv.h C11 & C++17 reference tests (ASan + UBSan)
#
# SPDX-License-Identifier: MIT OR Apache-2.0

CC  ?= cc
CXX ?= c++

SAN_FLAGS   ?= -fsanitize=address,undefined -fno-omit-frame-pointer
CFLAGS_C11   = -std=c11 -O2 -g -Wall -Wextra -Werror -pedantic -Wshadow -Wconversion $(SAN_FLAGS)
CXXFLAGS_17  = -std=c++17 -O2 -g -Wall -Wextra -Werror -Wshadow $(SAN_FLAGS)
LDFLAGS      = -lm $(SAN_FLAGS)

BUILD_DIR     = build
TEST_C        = $(BUILD_DIR)/test_mongrelkv_c
TEST_C_UCHAR  = $(BUILD_DIR)/test_mongrelkv_c_uchar
TEST_C_SWAR   = $(BUILD_DIR)/test_mongrelkv_c_swar
TEST_CPP      = $(BUILD_DIR)/test_mongrelkv_cpp
TEST_MULTITU  = $(BUILD_DIR)/test_multitu
TEST_STATIC   = $(BUILD_DIR)/test_static
TEST_INCORDER = $(BUILD_DIR)/test_incorder
TEST_CUDA     = $(BUILD_DIR)/test_mongrelkv_cuda

NVCC ?= nvcc

.PHONY: all test cuda-test clean

all: $(TEST_C) $(TEST_C_UCHAR) $(TEST_C_SWAR) $(TEST_CPP) $(TEST_MULTITU) $(TEST_STATIC) $(TEST_INCORDER)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_C): mongrelkv.h tests/test_mongrelkv_c.c | $(BUILD_DIR)
	$(CC) $(CFLAGS_C11) tests/test_mongrelkv_c.c -o $@ $(LDFLAGS)

$(TEST_C_UCHAR): mongrelkv.h tests/test_mongrelkv_c.c | $(BUILD_DIR)
	$(CC) $(CFLAGS_C11) -funsigned-char tests/test_mongrelkv_c.c -o $@ $(LDFLAGS)

$(TEST_C_SWAR): mongrelkv.h tests/test_mongrelkv_c.c | $(BUILD_DIR)
	$(CC) $(CFLAGS_C11) -DMONGRELKV_DISABLE_HW_SIMD tests/test_mongrelkv_c.c -o $@ $(LDFLAGS)

$(TEST_CPP): mongrelkv.h tests/test_mongrelkv_cpp.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_17) tests/test_mongrelkv_cpp.cpp -o $@ $(LDFLAGS)

# Verify clean multi-translation-unit separation (one impl TU + one header-only TU)
$(BUILD_DIR)/tu_impl.o: mongrelkv.h | $(BUILD_DIR)
	printf '#define MONGRELKV_IMPLEMENTATION\n#include "mongrelkv.h"\n' | \
		$(CC) $(CFLAGS_C11) -I. -x c -c - -o $@

$(BUILD_DIR)/tu_caller.o: mongrelkv.h | $(BUILD_DIR)
	printf '#include "mongrelkv.h"\nint main(void){uint8_t d[32];mk_sha256((const uint8_t*)"ok",2,d);return d[0]==0&&d[1]==0;}\n' | \
		$(CC) $(CFLAGS_C11) -I. -x c -c - -o $@

$(TEST_MULTITU): $(BUILD_DIR)/tu_impl.o $(BUILD_DIR)/tu_caller.o
	$(CC) $^ -o $@ $(LDFLAGS)

# Verify MONGRELKV_STATIC compiles with zero -Wunused-function warnings
$(TEST_STATIC): mongrelkv.h | $(BUILD_DIR)
	printf '#define MONGRELKV_STATIC\n#define MONGRELKV_IMPLEMENTATION\n#include "mongrelkv.h"\nint main(void){return mk_crc32((const uint8_t*)"123456789",9)==0xCBF43926u?0:1;}\n' | \
		$(CC) $(CFLAGS_C11) -I. -x c - -o $@ $(LDFLAGS)

# Verify standard headers included BEFORE mongrelkv.h work with -D_POSIX_C_SOURCE=200809L
$(TEST_INCORDER): mongrelkv.h | $(BUILD_DIR)
	printf '#include <stdio.h>\n#define MONGRELKV_IMPLEMENTATION\n#include "mongrelkv.h"\nint main(void){return (MK_HAS_CONFINED_POSIX_LOADER==1 && mk_has_confined_posix_loader()==1)?0:1;}\n' | \
		$(CC) $(CFLAGS_C11) -D_POSIX_C_SOURCE=200809L -I. -x c - -o $@ $(LDFLAGS)

test: all
	./$(TEST_C)
	./$(TEST_C_UCHAR)
	./$(TEST_C_SWAR)
	./$(TEST_CPP)
	./$(TEST_MULTITU)
	./$(TEST_STATIC)
	./$(TEST_INCORDER)

cuda-test: mongrelkv_cuda.cuh tests/test_mongrelkv_cuda.cu | $(BUILD_DIR)
	$(NVCC) -O3 -arch=native -Xcompiler -Wall,-Wextra,-Werror tests/test_mongrelkv_cuda.cu -o $(TEST_CUDA)
	./$(TEST_CUDA)

clean:
	rm -rf $(BUILD_DIR)
