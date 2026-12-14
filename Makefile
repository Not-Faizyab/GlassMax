CXX := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Iinclude -Ithird_party/cadical/src
DBGFLAGS := -std=c++20 -g -O1 -fsanitize=address,undefined -Wall -Wextra -Iinclude -Ithird_party/cadical/src
CADICAL := third_party/cadical/build/libcadical.a
DEPS := include/wcnf.hpp include/totalizer.hpp include/v3_engine.hpp include/v3_weighted.hpp include/v3_prep.hpp include/v3_nuwls.hpp third_party/cadical/src/glassbox.hpp

.PHONY: all debug test-frontier2 test-invariants test-regressions clean

all: glassmax

glassmax: src/main.cpp $(DEPS) $(CADICAL)
	$(CXX) $(CXXFLAGS) src/main.cpp $(CADICAL) -o glassmax

debug: src/main.cpp $(DEPS) $(CADICAL)
	$(CXX) $(DBGFLAGS) src/main.cpp $(CADICAL) -o glassmax_dbg

test-frontier2: build/test_frontier2
	./build/test_frontier2

build/test_frontier2: fuzz/test_frontier2.cpp $(DEPS) $(CADICAL)
	mkdir -p build
	$(CXX) $(DBGFLAGS) $< $(CADICAL) -o $@

build/test_glassbox_invariants: fuzz/test_glassbox_invariants.cpp $(DEPS) $(CADICAL)
	mkdir -p build
	$(CXX) $(DBGFLAGS) $< $(CADICAL) -o $@

build/test_encodings_invariants: fuzz/test_encodings_invariants.cpp $(DEPS) $(CADICAL)
	mkdir -p build
	$(CXX) $(DBGFLAGS) $< $(CADICAL) -o $@

build/test_encodings_diff: fuzz/test_encodings_diff.cpp $(DEPS) $(CADICAL)
	mkdir -p build
	$(CXX) $(DBGFLAGS) $< $(CADICAL) -o $@

build/test_nuwls_diff: fuzz/test_nuwls_diff.cpp $(DEPS) $(CADICAL)
	mkdir -p build
	$(CXX) $(DBGFLAGS) $< $(CADICAL) -o $@

test-invariants: build/test_frontier2 build/test_glassbox_invariants build/test_encodings_invariants build/test_encodings_diff build/test_nuwls_diff
	./build/test_frontier2
	./build/test_glassbox_invariants
	./build/test_encodings_invariants
	./build/test_encodings_diff
	./build/test_nuwls_diff

test-regressions: glassmax glassmax_dbg
	python3 -u fuzz/test_regressions.py ./glassmax
	python3 -u fuzz/test_regressions.py ./glassmax_dbg

clean:
	rm -f glassmax glassmax_dbg build/test_frontier2 build/test_glassbox_invariants build/test_encodings_invariants build/test_encodings_diff build/test_nuwls_diff
