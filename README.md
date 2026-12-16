# Stochastic candidate selection in Newton tree boosting

Course article and implementation for Pattern Recognition, 2026.2.

Juliano Eleno Silva Pádua (corresponding), julianopadua@estudante.ufscar.br
Alexandre Luis Magalhães Levada, alexandre.levada@ufscar.br

Department of Computing, Federal University of São Carlos.

The article PDF is [manuscript.pdf](manuscript.pdf), and its source is [manuscript/main.tex](manuscript/main.tex). The presentation slides are in [presentation.pdf](presentation.pdf) (source in [presentation/main.tex](presentation/main.tex)), and the video presentation is available on YouTube at https://youtu.be/HxI-ITjJ2yg.

## Install

The experiment package needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cd experiment
uv sync
uv run pytest
```

The console command is `candidate-boosting`.

## Data

Wisconsin Diagnostic, Adult, and white Wine Quality are downloaded from the UCI archive the first time a run needs them. The archives are cached under `build/data` and are not stored in git. The license recorded by the loader is CC BY 4.0.

## Numbers in the PDF

The tables and figures were produced from a completed pilot and a supplementary run on the same grouped splits. Those run directories are not in this repository. The files under `manuscript/generated` are what the PDF includes. Rebuilding the PDF does not refit the models.

```bash
make pdf
```

A new run writes a new directory under `build/` and leaves the printed numbers in place unless `manuscript/generated` is replaced. Do not treat a smoke run as a result.

```bash
cd experiment
uv run candidate-boosting freeze --config config/smoke.yaml --run ../build/smoke
uv run candidate-boosting run --run ../build/smoke
uv run candidate-boosting report --run ../build/smoke
```

The primary contrasts are native XGBoost (A), one continuation (B), gain-only selection (C), and gain-constrained diversity (D). LightGBM and the time-matched native fit are supplementary. The article reports the intervals from the completed runs, including contrasts whose intervals include zero.

## Layout

- `experiment/` contains the package, lockfile, tests, and configs.
- `manuscript/` contains the arXiv-style source, bibliography, and generated tables and figures.
- `presentation/` contains the Beamer slide source and institutional logo asset.
