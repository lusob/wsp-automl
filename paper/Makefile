# make          regenerate every table/figure/number from bench/results, then build main.pdf
# make check    fail if any \num{...} key is undefined or any reference/citation is unresolved
# make arxiv    build arxiv.tar.gz (main.tex, main.bbl, generated/) for upload: arXiv compiles with pdflatex
PY ?= ../.venv/bin/python

all: main.pdf

generated/numbers.tex: make_assets.py ../bench/results/results.jsonl
	$(PY) make_assets.py

main.pdf: main.tex refs.bib generated/numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

check: main.pdf
	@! grep -E "Undefined number|Reference .* undefined|Citation .* undefined" main.log || (echo "unresolved items above"; exit 1)
	@echo "all numbers, references and citations resolved"

arxiv: check
	rm -rf arxiv arxiv.tar.gz && mkdir -p arxiv/generated
	cp main.tex main.bbl arxiv/ && cp generated/*.tex generated/*.pdf arxiv/generated/
	tar -czf arxiv.tar.gz -C arxiv . && rm -rf arxiv
	@echo "arxiv.tar.gz ready"

clean:
	latexmk -C && rm -f arxiv.tar.gz

.PHONY: all check arxiv clean
