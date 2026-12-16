.PHONY: test pdf

test:
	cd experiment && uv sync --frozen && uv run --frozen pytest -q

pdf:
	mkdir -p build/manuscript
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/manuscript main.tex
	cp build/manuscript/main.pdf manuscript.pdf
