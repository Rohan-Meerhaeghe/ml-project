# Physics-Informed Neural Networks with PyTorch

This repository explores **Physics-Informed Neural Networks (PINNs)** using PyTorch. 
PINNs integrate physical laws, expressed as partial differential equations (PDEs), into the training of neural networks.  
This approach is especially useful when data is scarce but the governing physics is well-understood.

## Overview

This project demonstrates how to implement PINNs to solve PDEs by embedding physical constraints directly into the loss function of a neural network.  



## Installation 

### Clone the Repository

```
git clone https://github.com/Rohan-Meerhaeghe/ml-project
```

### Install the requirements

It is recommended to use a micromamba environment. You can of course use any virtual environment manager of your choice.
```
micromamba env create -n ml_env pip python=3.10   # Create a micromamba environment
micromamba activate ml_env      # activate the micromamba environment
```
Install the dependencies listed in pyproject.toml.
```
pip install .               
```

## Acknowledgments

Inspired by the following [excellent introduction](https://github.com/TheodoreWolf/pinns) from T. Wolf.

The Gross-Pitaevskii solver from [this repository](https://github.com/MarcinPlodzien/1D-Gross-Pitaevskii-equation) was used