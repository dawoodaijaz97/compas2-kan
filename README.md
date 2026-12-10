# COMPAS-2 × KAN: predicting the HOMO–LUMO gap

Digital Alchemy (FAU 43384), WS 2026/27. This project trains Kolmogorov–Arnold Networks (KANs) to predict the DFT HOMO–LUMO gap of cata-condensed hetero-polycyclic aromatic systems from the COMPAS-2 dataset. It tests how well they generalize out of distribution and adds new DFT data points where the models are weakest.

The plan, experiments and open questions are in [PLAN.md](PLAN.md).

## Setup

You need [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                     # creates .venv with all dependencies (CPU torch on Windows)
uv run python -c "import kan, rdkit, torch; print('ok')"
uv run jupyter lab          # notebooks
```

## Layout

| Path | What goes there |
|---|---|
| `data/raw/` | COMPAS-2 files as downloaded (not tracked) |
| `data/processed/` | Featurized tables, e.g. parquet (not tracked) |
| `data/splits/` | Frozen train/val/test index files for every split (tracked: all models use the same splits) |
| `data/dft_new/` | Our own new DFT results, parsed into the same columns as COMPAS-2D (tracked) |
| `dft/` | DFT input templates, Slurm job scripts and parsers. Raw runs go in `dft/runs/` (not tracked) |
| `src/compas_kan/` | Python package: loading, features, splits, models, training, evaluation |
| `configs/` | Experiment configs (YAML) |
| `scripts/` | Command-line entry points (download, featurize, train, evaluate) |
| `notebooks/` | EDA and analysis |
| `results/` | Metric tables and figures for the report. Checkpoints go in `results/runs/` (not tracked) |
| `report/` | The written report |
| `notes/` | Weekly meeting notes |

## Data source

COMPAS-2: E. Mayo Yanes, S. Chakraborty, R. Gershoni-Poranne (2024), *COMPAS-2: a dataset of cata-condensed hetero-polycyclic aromatic systems*, Sci. Data 11, 97, doi:10.1038/s41597-024-02927-8. Data repository: https://gitlab.com/porannegroup/compas (CC BY 4.0).
