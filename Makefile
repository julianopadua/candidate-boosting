.PHONY: test pdf manuscript presentation

test:
	cd experiment && uv sync --frozen && uv run --frozen pytest -q

pdf: manuscript presentation

manuscript:
	mkdir -p build/manuscript
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/manuscript main.tex
	cp build/manuscript/main.pdf manuscript.pdf

presentation:
	mkdir -p build/presentation
	cd presentation && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/presentation main.tex
	cp build/presentation/main.pdf presentation.pdf
