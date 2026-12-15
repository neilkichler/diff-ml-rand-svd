from __future__ import annotations
import jax
import jax.numpy as jnp
from jax import vmap
from jax import random as jrandom
import equinox as eqx

from jaxtyping import Array, Float, PRNGKeyArray

from diff_ml.typing import DifferentialData
from diff_ml.reference_models.reference_model_class import ReferenceModel
from diff_ml.utils import mse, MakeScalar, generate_random_vectors
from diff_ml.losses.directions import (
    PCA_of_dydx_directions,
    append_orthogonal_random_directions,
    get_3rd_rand_SVD_directions,
    get_rand_SVD_directions,
    get_rand_SVD_directions_per_x,
)
from diff_ml.ad import hvp_batch, t3vp_batch, hvp_batch_per_input


def standard_loss_fn(model, batch: DifferentialData):
    """
    0th order loss function
    """
    x = batch.x
    y = batch.y
    y_pred = vmap(model)(x)
    value_loss = mse(y_pred, y)
    return value_loss



def first_order_loss_fn(model, batch: DifferentialData):
    """
    1st order loss function
    """
    dydx_pred = vmap(eqx.filter_grad(MakeScalar(model)))(batch.x)
    assert(dydx_pred.shape == batch.dy.shape)

    grad_loss = mse(dydx_pred, batch.dy)

    return grad_loss


def value_and_first_order_loss_fn(model, batch: DifferentialData):
    """
    Compute 0th- and 1st-order losses in a single forward+reverse pass of the surrogate.
    """
    y_pred, dydx_pred = vmap(eqx.filter_value_and_grad(MakeScalar(model)))(batch.x)
    assert dydx_pred.shape == batch.dy.shape
    return mse(y_pred, batch.y), mse(dydx_pred, batch.dy)


def compute_second_order_targets(
    batch: DifferentialData,
    key: PRNGKeyArray,
    ref_model: ReferenceModel,
    streaming_dirs: Array | None,
    variant: str,
    k: int,
    p: int,
    q: int,
    k_rand: int = 1,
    target_key: PRNGKeyArray | None = None,
):
    """
    Select 2nd-order supervision directions and compute reference target HVPs.
    Independent of surrogate parameters, so it can be hoisted outside value_and_grad.
    """
    if variant not in ["random", "pcady", "batchSVD", "3rdBatchSVD", "perXSVD", "streaming", "fullHessian"]:
        raise ValueError("variant must be either random, pcady, batchSVD, 3rdBatchSVD, perXSVD, streaming or fullHessian")

    iteration_data = {}
    x = batch.x  # (b, d)
    k = min(k, ref_model.n_dims)
    ref_fn = ref_model.reference_fn()
    if target_key is None:
        sketch_key, hvp_target_key = jrandom.split(key)
    else:
        sketch_key, hvp_target_key = key, target_key

    mode = "none"
    directions = None
    dirs_per_x = None

    if variant == "fullHessian":
        mode = "none"
    elif variant == "pcady":
        mode = "batch_averaged"
        directions, _, _ = PCA_of_dydx_directions(dydx=batch.dy)
        directions = directions[:k, :]
        iteration_data["directions"] = directions
    elif variant == "random":
        mode = "batch_averaged"
        sketch_key, subkey = jrandom.split(sketch_key)
        directions = generate_random_vectors((k, ref_model.n_dims), key=subkey, normalize=True)
        iteration_data["directions"] = directions
    elif variant in ("batchSVD", "3rdBatchSVD"):
        mode = "batch_averaged"
        sketch_key, svd_key = jrandom.split(sketch_key)
        directions, _, _, _ = get_rand_SVD_directions(
            ref_model=ref_model,
            f=ref_fn,
            x=x,
            k=k,
            key=svd_key,
            oversampling_p=p,
            power_iteration_q=q,
        )
        iteration_data["directions"] = directions
    elif variant == "perXSVD":
        mode = "per_input"
        sketch_key, svd_key = jrandom.split(sketch_key)
        dirs_per_x, _, _, _ = get_rand_SVD_directions_per_x(
            ref_model=ref_model,
            f=ref_fn,
            X=x,
            k=k,
            key=svd_key,
            oversampling_p=p,
            power_iteration_q=q,
        )
        iteration_data["directions"] = dirs_per_x
    elif variant == "streaming":
        mode = "batch_averaged"
        directions = streaming_dirs
        iteration_data["directions"] = streaming_dirs

    if mode == "batch_averaged" and variant in ("batchSVD", "3rdBatchSVD", "pcady", "streaming") and k_rand > 0:
        sketch_key, rand_dir_key = jrandom.split(sketch_key)
        directions = append_orthogonal_random_directions(directions, k_rand=k_rand, key=rand_dir_key)
        iteration_data["directions"] = directions

    if mode == "per_input":
        target_hvps = hvp_batch_per_input(
            f=ref_fn,
            inputs=x,
            directions=dirs_per_x,
            batch_key=hvp_target_key,
        )
        return mode, dirs_per_x, target_hvps, iteration_data
    elif mode == "batch_averaged":
        target_hvps = hvp_batch(
            f=ref_fn,
            inputs=x,
            directions=directions,
            batch_key=hvp_target_key,
        )
        return mode, directions, target_hvps, iteration_data
    else:
        directions = jnp.eye(ref_model.n_dims)
        target_hvps = hvp_batch(
            f=ref_fn,
            inputs=x,
            directions=directions,
            batch_key=hvp_target_key,
        )
        return mode, directions, target_hvps, iteration_data


def second_order_loss_fn(
    model: eqx.nn.MLP,
    batch: DifferentialData,
    key: PRNGKeyArray,
    ref_model: ReferenceModel,
    streaming_dirs: Array | None,
    streaming_svals: Array | None,
    variant: str,
    k: int,
    p: int,
    q: int,
    k_rand: int = 1,
    precomputed: tuple | None = None,
):
    """
    2nd order loss function with different ways to get directions to compare HVPs into.
    """
    if precomputed is None:
        mode, directions, target_hvps, iteration_data = compute_second_order_targets(
            batch=batch,
            key=key,
            ref_model=ref_model,
            streaming_dirs=streaming_dirs,
            variant=variant,
            k=k,
            p=p,
            q=q,
            k_rand=k_rand,
        )
    else:
        mode, directions, target_hvps, iteration_data = precomputed

    x = batch.x
    if mode == "per_input":
        pred_hvps = hvp_batch_per_input(
            f=MakeScalar(model),
            inputs=x,
            directions=directions,
        )
    else:
        pred_hvps = hvp_batch(
            f=MakeScalar(model),
            inputs=x,
            directions=directions,
        )

    assert target_hvps.shape == pred_hvps.shape
    hess_loss = mse(pred_hvps, target_hvps)
    return hess_loss, iteration_data






def third_order_loss_fn(model: eqx.nn.MLP, batch: DifferentialData, key, ref_model, U_H, k) -> Float:
    """
    3rd order loss function comparing 3rd oder differential Tensor-vector products (T3VPs)
    """
    x = batch.x
    k = min(k, ref_model.n_dims)  # ensure k does not exceed the number of dimensions
    ref_fn = ref_model.reference_fn()

    # get important direction pairs v_i w_i
    dirs_v, dirs_w = get_3rd_rand_SVD_directions(
                                    ref_model=ref_model,
                                    f=ref_fn,
                                    x=x,
                                    U_H=U_H,
                                    k=k,
                                    key=key
                                    )
    #rand_dirs = generate_random_vectors((k, ref_model.n_dims), key=key, normalize=True)
    #dirs_v = rand_dirs
    #dirs_w = rand_dirs

    # T3VPs targets
    target_t3vps = t3vp_batch(
        f=ref_fn,
        inputs=x, 
        v_dirs=dirs_v,
        w_dirs=dirs_w,
        batch_key=key
    )

    # T3VPs predictions
    pred_t3vps = t3vp_batch(
        f=MakeScalar(model),
        inputs=x, 
        v_dirs=dirs_v,
        w_dirs=dirs_w
    )

    # loss
    t3_loss = mse(pred_t3vps, target_t3vps)

    return t3_loss




