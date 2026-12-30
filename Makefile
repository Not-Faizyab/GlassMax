CXX := g++
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Iinclude -Ithird_party/cadical/src
DBGFLAGS := -std=c++20 -g -O1 -fsanitize=address,undefined -Wall -Wextra -Iinclude -Ithird_party/cadical/src
# Submitted binaries must be static. Sanitizer builds cannot be.
LDFLAGS := -static
CADICAL := third_party/cadical/build/libcadical.a
TESTS := test_frontier2 test_glassbox_invariants test_encodings_invariants \
         test_oll_and_prop_invariants test_encodings_diff test_nuwls_diff test_nuwls_restart test_count_bound test_goal_pass test_step_search
TEST_BINS := $(addprefix build/,$(TESTS))
DEPFLAGS = -MMD -MP -MF build/$(@F).d

.PHONY: all debug test-frontier2 test-invariants test-regressions test-regressions-permitted test-simplify test-soft-only test-soft-search test-reduced-search test-step-search test-flip-pass test-core-proofs test-count-bound test-heavy-softs test-submission clean

all: glassmax

# Rebuild the archive as a unit when CaDiCaL's internal layout changes.
$(CADICAL): $(wildcard third_party/cadical/src/*.hpp third_party/cadical/src/*.cpp)
	$(MAKE) -C third_party/cadical/build libcadical.a

glassmax: src/main.cpp $(CADICAL)
	mkdir -p build
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) src/main.cpp $(CADICAL) $(LDFLAGS) -o glassmax

debug: glassmax_dbg

glassmax_dbg: src/main.cpp $(CADICAL)
	mkdir -p build
	$(CXX) $(DEPFLAGS) $(DBGFLAGS) src/main.cpp $(CADICAL) -o glassmax_dbg

test-frontier2: build/test_frontier2
	./build/test_frontier2

build/test_%: fuzz/test_%.cpp $(CADICAL)
	mkdir -p build
	$(CXX) $(DEPFLAGS) $(DBGFLAGS) $< $(CADICAL) -o $@

test-invariants: $(TEST_BINS)
	@set -e; for test in $^; do ./$$test; done

test-regressions: glassmax glassmax_dbg
	python3 -u fuzz/test_regressions.py ./glassmax
	python3 -u fuzz/test_regressions.py ./glassmax_dbg

test-regressions-permitted: glassmax glassmax_dbg
	python3 -u fuzz/test_permitted_regressions.py ./glassmax --ndebug-overshoot
	python3 -u fuzz/test_permitted_regressions.py ./glassmax_dbg

test-simplify: glassmax glassmax_dbg
	python3 -u fuzz/test_simplify.py ./glassmax 120
	python3 -u fuzz/test_simplify.py ./glassmax_dbg 60

test-soft-only: glassmax glassmax_dbg
	python3 -u fuzz/test_soft_only.py ./glassmax 24
	python3 -u fuzz/test_soft_only.py ./glassmax_dbg 6

test-reduced-search: glassmax glassmax_dbg
	python3 -u fuzz/test_reduced_search.py ./glassmax 60
	python3 -u fuzz/test_reduced_search.py ./glassmax_dbg 15

test-step-search: glassmax glassmax_dbg
	python3 -u fuzz/test_step_search.py ./glassmax 60
	python3 -u fuzz/test_step_search.py ./glassmax_dbg 15

test-flip-pass: glassmax glassmax_dbg
	python3 -u fuzz/test_flip_pass.py ./glassmax 40
	python3 -u fuzz/test_flip_pass.py ./glassmax_dbg 10

test-soft-search: glassmax glassmax_dbg
	python3 -u fuzz/test_soft_search.py ./glassmax 12
	python3 -u fuzz/test_soft_search.py ./glassmax_dbg 3

test-core-proofs: glassmax glassmax_dbg
	python3 -u fuzz/test_core_proofs.py ./glassmax 24
	python3 -u fuzz/test_core_proofs.py ./glassmax_dbg 6

test-count-bound: glassmax glassmax_dbg
	python3 -u fuzz/test_count_bound.py ./glassmax 24
	python3 -u fuzz/test_count_bound.py ./glassmax_dbg 6

test-heavy-softs: glassmax glassmax_dbg
	python3 -u fuzz/test_heavy_softs.py ./glassmax 60
	python3 -u fuzz/test_heavy_softs.py ./glassmax_dbg 12

test-submission: glassmax glassmax_dbg
	python3 -u fuzz/test_submission.py ./glassmax --static
	python3 -u fuzz/test_submission.py ./glassmax_dbg

DEPFILES := $(addsuffix .d,$(addprefix build/,glassmax glassmax_dbg $(TESTS)))
-include $(DEPFILES)

clean:
	rm -f glassmax glassmax_dbg $(TEST_BINS) $(DEPFILES)
