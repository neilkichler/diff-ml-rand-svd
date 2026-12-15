# Efficient Higher-Order Differential Machine Learning

This repository contains the code for my [M.Sc. thesis](https://johannes-wilhelm.com/wp-content/uploads/2026/01/Efficient_Higher_Order_Sobolev_Training_via_Randomized_Hessian_Sketching.pdf) at RWTH Aachen University.

The project explores higher-order differential machine learning for surrogate modelling, with a focus on learning curvature and higher-order derivative information without requiring full second- and third-order supervision. The implementation uses randomized sketching methods and JAX for automatic differentiation, and applies them to option-pricing and analytic benchmark problems.

The project builds on [diff-ml](https://github.com/neilkichler/diff-ml) developed by Neil Kicher.

## Installation
Clone the repo and execute the following inside the root folder.

```bash
python -m pip install -e .
```

> Requires Python 3.12+, [JAX](https://github.com/google/jax) 0.12.1+ and [Equinox](https://github.com/patrick-kidger/equinox) 0.13.8+.



## Repository Structure

```text
diff_ml/
├── ad.py                         # Automatic differentiation utilities
├── losses/
│   ├── directions.py             # Supervision direction selection
│   └── regression.py             # Sobolev loss functions
├── nn/
│   └── train.py                   # Main training and evaluation pipeline
└── reference_models/
    ├── bachelier.py               # Bachelier pricing model
    ├── heston.py                  # Heston pricing model
    └── reference_model_class.py   # Abstract reference model interface

examples/
├── example.py                     # Minimal training example
├── other_plots.ipynb              # Additional plots and analysis
└── rmse_curves.ipynb              # RMSE curves and model comparison
```

## Training Pipeline

### Minimal Training Example

A minimal example demonstrating a complete training run is provided in
[`examples/example.py`](examples/example.py). The script illustrates how to:

- Initialize a JAX pseudo-random number generator (PRNG) key.
- Set up a reference model and generate a test set.
- Configure the surrogate neural network (MLP).
- Configure the training parameters and supervision strategy.
- Run the training and evaluation pipeline.

### Training Loop

The main training routine, `train(...)`, is implemented in
[`diff_ml/nn/train.py`](diff_ml/nn/train.py). At each training iteration:

1. A batch of inputs is sampled from the reference model.
2. The individual loss terms of the Sobolev objective are computed,
   weighted, and combined through `total_loss_fn(...)`.
3. Gradients with respect to the surrogate's parameters and, if enabled,
   the learnable uncertainty weights are computed.
4. The optimizer updates the trainable parameters.

The surrogate is evaluated against the test set at the end of each epoch.
Randomness is managed through explicit JAX PRNG keys.

### Second-Order Supervision and Direction Selection

The individual Sobolev loss terms are implemented in
[`diff_ml/losses/regression.py`](diff_ml/losses/regression.py).

Rather than matching full Hessian matrices, the directional second-order
loss (`second_order_loss_fn(...)`) compares Hessian-vector products (HVPs)
of the surrogate and the reference function along selected supervision
directions.

The direction selection methods are implemented in
[`diff_ml/losses/directions.py`](diff_ml/losses/directions.py)
and include:

- **Random directions:** Randomly sampled supervision directions.
- **Gradient PCA:** Principal components of the reference function's
  gradients.
- **Batch-wise randomized SVD:** Approximation of the dominant curvature
  directions using randomized Hessian sketching.
- **Streaming Hessian sketching:** Iterative updates of the estimated
  dominant curvature subspace throughout training.

Full Hessian supervision is also supported by using all coordinate
directions.

For batch-wise randomized SVD, `get_rand_SVD_directions(...)` computes
the supervision directions based on the current batch. The mean squared
error between the corresponding HVPs then constitutes the second-order
component of the combined Sobolev loss.

### Automatic Differentiation

The automatic differentiation utilities are implemented in
[`diff_ml/ad.py`](diff_ml/ad.py).

`hvp_batch(...)` computes Hessian-vector products for
a batch of input points and supervision directions without explicitly
constructing the Hessian matrices. It uses nested `jax.vmap` operations
to vectorize the computations over inputs and directions.

Individual PRNG keys can optionally be passed to support stochastic
reference functions.

## Adding Custom Reference Models

All reference models adhere to a common interface defined by the
abstract `ReferenceModel` class in
[`diff_ml/reference_models/reference_model_class.py`](diff_ml/reference_models/reference_model_class.py).

To integrate a new reference model into the training pipeline, implement
this interface and provide the required methods for sampling and
function evaluation.

The main requirements are:

- A scalar-valued reference function accepting an input vector.
- Compatibility with JAX's automatic differentiation and vectorization.
- The required methods for input sampling and evaluation.
- Explicit PRNG key handling if the reference function is stochastic.

Input and output normalization (mean-centering and unit variance) is
recommended to improve training stability, but is not mandatory.
When normalization is used, the reference function internally
reconstructs the raw inputs, evaluates the underlying function, and
returns the normalized output.

The existing [Bachelier](diff_ml/reference_models/bachelier.py) and
[Heston](diff_ml/reference_models/heston.py) implementations can serve
as templates for adding custom reference models.
