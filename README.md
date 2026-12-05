# closed-form-discrete-diffusion-guidance-investigation

This repository contains the code used to run the experiments in the paper: [How
Reliable are Intermediate Rewards for SMC-based Guidance in Masked Discrete Diffusion
Models? A Closed-Form Analysis](https://arxiv.org/abs/2611.40081), presented at the 2nd Workshop on Principles of Generative Modelling (PriGM) at NeurIPS 2026. Code for running experiments can be found in `notebooks/experiments.py`.

### Getting Started

We used [uv](https://docs.astral.sh/uv/) for managing dependencies. In order to set up a virtual environment with all necessary dependencies installed, run the command:

```
uv sync --all-groups
```

We use [jupytext](https://jupytext.org/) to manage Jupyter notebooks. In order to
convert `notebooks/experiments.py` to `.ipynb` run the command:

```
uv run jupytext --to ipynb notebooks/experiments.py
```

### Citation

[The paper](https://arxiv.org/abs/2611.40081) accompanying this repository can be cited as:

```bibtex
@inproceedings{christie2026reliable,
  title={How Reliable are Intermediate Rewards for {SMC}-based Guidance in Masked Discrete Diffusion Models? A Closed-Form Analysis},
  author={Christie, Thomas and Moss, Henry and Ek, Carl Henrik and Hennig, Philipp},
  booktitle={NeurIPS 2026 Workshop on Principles of Generative Modelling (PriGM)},
  year={2026}
}
```
