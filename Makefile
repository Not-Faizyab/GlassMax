CXX := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Iinclude -Ithird_party/cadical/src
DBGFLAGS := -std=c++20 -g -O1 -fsanitize=address,undefined -Wall -Wextra -Iinclude -Ithird_party/cadical/src
CADICAL := third_party/cadical/build/libcadical.a

.PHONY: all debug clean

all: glassmax

glassmax: src/main.cpp include/wcnf.hpp include/totalizer.hpp $(CADICAL)
	$(CXX) $(CXXFLAGS) src/main.cpp $(CADICAL) -o glassmax

debug: src/main.cpp include/wcnf.hpp include/totalizer.hpp $(CADICAL)
	$(CXX) $(DBGFLAGS) src/main.cpp $(CADICAL) -o glassmax_dbg

clean:
	rm -f glassmax glassmax_dbg
