CXX := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Iinclude -Ithird_party/cadical/src
DBGFLAGS := -std=c++20 -g -O1 -fsanitize=address,undefined -Wall -Wextra -Iinclude -Ithird_party/cadical/src
CADICAL := third_party/cadical/build/libcadical.a
DEPS := include/wcnf.hpp include/totalizer.hpp include/v3_engine.hpp include/v3_weighted.hpp include/v3_prep.hpp include/v3_nuwls.hpp third_party/cadical/src/glassbox.hpp

.PHONY: all debug test-frontier2 clean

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

clean:
	rm -f glassmax glassmax_dbg build/test_frontier2
