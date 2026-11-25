# COMP 480/580 final project: stop rule and MinHash redundancy filter for NanoAgent, evaluated on RUSH Lab.
# Run from this folder. NANOAGENT is a checkout of our fork (github.com/aneesha2500/nanoagent, branch minhash-dedup).
NANOAGENT ?= ../../../nanoagent/nanoagent
RUSH = eval "$$(cd $(NANOAGENT) && uv run python $(CURDIR)/rush_env.py)"
TRIALS ?= 3

.PHONY: help setup test task0 experiment reference results plot clean-plot

help:
	@echo "make setup       clone our NanoAgent fork next to this repo and install it (uv)"
	@echo "make test        run the tests of the stop rule, the MinHash filter and the astra harness"
	@echo "make task0       Task 0: RUSH Lab's own nanoagent on each task, 3 times (needs RUSH Lab open and signed in)"
	@echo "make experiment  publish the 5 benchmarks and run base, stop and minhash, $(TRIALS) trials"
	@echo "make reference   the same benchmarks with RUSH Lab's own nanoagent harness"
	@echo "make results     the summary table (results/summary.csv) and the main plot (results/input_tokens.png)"

setup:
	test -d $(NANOAGENT) || git clone -b minhash-dedup https://github.com/aneesha2500/nanoagent.git $(NANOAGENT)/..
	cd $(NANOAGENT) && uv sync

test:
	cd $(NANOAGENT) && uv run pytest -q test/test_stop.py test/test_dedup.py test/test_astra.py

task0:
	$(RUSH) && cd $(NANOAGENT) && uv run python $(CURDIR)/task0.py

experiment:
	$(RUSH) && cd $(NANOAGENT) && uv run python $(CURDIR)/experiment.py --trials $(TRIALS)

reference:
	$(RUSH) && cd $(NANOAGENT) && uv run python $(CURDIR)/experiment.py --trials $(TRIALS) --harnesses nanoagent --out $(CURDIR)/results/reference

results: plot
	python3 summarize.py

plot:
	cd $(NANOAGENT) && uv run --with matplotlib python $(CURDIR)/plot_results.py
