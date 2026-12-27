# Makefile for mongrelkv.h C11 & C++17 reference tests (ASan + UBSan)
#
# SPDX-License-Identifier: MIT OR Apache-2.0

CC  ?= cc
CXX ?= c++

SAN_FLAGS   ?= -fsanitize=address,undefined -fno-omit-frame-pointer
CFLAGS_C11   = -std=c11 -O2 -g -Wall -Wextra -Werror -pedantic -Wshadow -Wconversion $(SAN_FLAGS)
CXXFLAGS_17  = -std=c++17 -O2 -g -Wall -Wextra -Werror -Wshadow $(SAN_FLAGS)
LDFLAGS      = -lm $(SAN_FLAGS)

BUILD_DIR    = build
TEST_C       = $(BUILD_DIR)/test_mongrelkv_c
TEST_CPP     = $(BUILD_DIR)/test_mongrelkv_cpp
TEST_MULTITU = $(BUILD_DIR)/test_multitu
TEST_STATIC  = $(BUILD_DIR)/test_static

.PHONY: all test clean

all: $(TEST_C) $(TEST_CPP) $(TEST_MULTITU) $(TEST_STATIC)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TEST_C): mongrelkv.h tests/test_mongrelkv_c.c | $(BUILD_DIR)
	$(CC) $(CFLAGS_C11) tests/test_mongrelkv_c.c -o $@ $(LDFLAGS)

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

test: all
	./$(TEST_C)
	./$(TEST_CPP)
	./$(TEST_MULTITU)
	./$(TEST_STATIC)

clean:
	rm -rf $(BUILD_DIR)
