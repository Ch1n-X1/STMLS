# STMLS

STMLS (Spatial Transcriptomic Moving Least Squares) reconstructs virtual sections between registered spatial transcriptomics sections. It predicts cell or spot locations, gene expression and labels at a requested depth. One fit can generate multiple sections between the same two inputs.

## Tutorials and documentation

[**Online documentation**](https://stmls-tutorial.readthedocs.io/en/latest/)

Both tutorials include the code, cross-validation results and expression maps.

- [MERFISH mouse preoptic area](https://stmls-tutorial.readthedocs.io/en/latest/notebooks/00_mouse_preoptic.html) · Generate a planar section and visualize *Gda*.
- [Deep-STARmap mouse brain](https://stmls-tutorial.readthedocs.io/en/latest/notebooks/01_mouse_brain.html) · Generate a 3D slab and visualize *TTR*.

[Installation and setup](https://stmls-tutorial.readthedocs.io/en/latest/install.html) · [Input format](docs/input_format.md) · [Cross-validation](docs/cross_validation.md) · [Running STMLS](docs/runtime.md)

[Download notebooks and data](https://github.com/Ch1n-X1/STMLS_tutorial/archive/refs/heads/main.zip) · [Offline documentation](https://github.com/Ch1n-X1/STMLS_tutorial/raw/refs/heads/main/STMLS-docs.zip)

## Installation

We recommend Python 3.10 in a fresh environment. Both tutorials run on a CPU.

```bash
git clone https://github.com/Ch1n-X1/STMLS.git
cd STMLS
conda create -n stmls python=3.10 pip -y
conda activate stmls
python -m pip install . -c constraints-tested.txt
```

For JupyterLab and the tutorial dependencies, use `python -m pip install ".[tutorial]" -c constraints-tested.txt` in the last step.

## Citation

If you use STMLS in your research, please cite the following manuscript and report the software version. [Citation metadata](CITATION.cff)

Chen, X., & Zhang, S. (2026). *STMLS reconstructs continuous 3D tissue from sparse spatial transcriptomic sections*. Unpublished manuscript.

## License

STMLS is distributed under the [MIT License](LICENSE). Include the copyright and permission notices when redistributing the software or substantial portions of it.
