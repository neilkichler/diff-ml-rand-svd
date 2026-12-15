from __future__ import annotations
import jax
import jax.numpy as jnp
import jax.random as jrandom
from jax import vmap
import equinox as eqx

from jaxtyping import Array, PyTree, PRNGKeyArray
from typing import Tuple

from diff_ml.ad import value_grad_and_hvp_batch, value_grad_and_hvp_batch_per_input
from diff_ml.losses.regression import (
    compute_second_order_targets,
    compute_third_order_targets,
    first_order_loss_fn,
    second_order_loss_fn,
    standard_loss_fn,
    third_order_loss_fn,
    value_and_first_order_loss_fn,
    value_first_and_second_order_loss_fn,
)
from diff_ml.losses.directions import (
    OnlineSubspaceState,
    StreamingHessianSketch,
    append_orthogonal_random_directions_per_sample,
    init_online_subspace,
    update_online_hessian_subspace,
    update_online_pca_subspace,
)
from diff_ml.reference_models.reference_model_class import ReferenceModel
from diff_ml.utils import generate_random_vectors, mse, rmse, MakeScalar
from diff_ml.approx_metrics import approx_metrics, approx_metrics_per_x
from diff_ml.typing import DifferentialData

import time
import optax





class UncertaintyWeighter(eqx.Module):
    """
    learnable uncertainties for up to 4 tasks
    s = log(sigma^2)
    """
    s0: jnp.ndarray = eqx.field(default_factory=lambda: jnp.array(0.003))
    s1: jnp.ndarray = eqx.field(default_factory=lambda: jnp.array(0.003))
    s2: jnp.ndarray = eqx.field(default_factory=lambda: jnp.array(0.003))
    s3: jnp.ndarray = eqx.field(default_factory=lambda: jnp.array(0.003))

    def combine(
        self,
        losses: jnp.ndarray,
        base_weights: jnp.ndarray,
        active_mask: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        combine losses weighted by base task priorities and learned uncertainties
        """
        s = jnp.stack([self.s0, self.s1, self.s2, self.s3])  # (4,)
        w = 0.5 * jnp.exp(-s)                                # (4,)
        eff_base = base_weights * active_mask

        # total loss over active tasks: sum( eff_base * (w * L + 0.5 * softplus(s)) )
        # Liebel & Korner (2018) regularizer log(1 + exp(s)) stays non-negative,
        # prevents s -> +inf, and mitigates unbounded drift in low-noise regimes.
        total = jnp.sum(eff_base * (w * losses + 0.5 * jax.nn.softplus(s)))

        return total, w * eff_base
    

class WeightedSurrogate(eqx.Module):
    """
    Wrapper class for surrogate MLP and learnable loss balancing weights
    """
    base: eqx.nn.MLP
    uw: UncertaintyWeighter = eqx.field(default_factory=UncertaintyWeighter)

    def __call__(self, *args, **kwargs):
        # normal call to the underlying MLP
        return self.base(*args, **kwargs)





def total_loss_fn(
    weighted_model: WeightedSurrogate,
    batch: DifferentialData,
    batch_key: PRNGKeyArray,
    ref_model: ReferenceModel,
    dirs_per_x: Array | None,
    Svals: Array | None,
    variant: str,
    k: int,
    p: int,
    q: int,
    learnable_loss_weights: bool = True,
    do_approx_metrics: bool = False,
    k_rand: int = 1,
    precomputed_2nd: tuple | None = None,
    precomputed_3rd: tuple | None = None,
    loss_scales: Array | None = None,
    normalize_loss_scales: bool = True,
    fused_2nd: tuple | None = None,
):
    """
    Combine 0th, 1st, 2nd and 3rd order losses with optional target-energy
    normalization and static or uncertainty-weighted balancing.
    """

    model = weighted_model.base

    L1 = 0.0
    L2 = 0.0
    L3 = 0.0
    iter_data = {}

    if variant == "value":
        L0 = standard_loss_fn(model, batch)
    elif fused_2nd is not None and variant not in ["value", "1st"]:
        directions_2nd, target_hvps_2nd, per_sample_2nd, rb_weights_sq, U_eval = fused_2nd
        L0, L1, L2 = value_first_and_second_order_loss_fn(
            model=model,
            x=batch.x,
            y=batch.y,
            dy=batch.dy,
            directions=directions_2nd,
            target_hvps=target_hvps_2nd,
            per_sample=per_sample_2nd,
            rb_weights_sq=rb_weights_sq,
        )
        iter_data["directions"] = U_eval
        if variant == "3rdBatchSVD":
            u_H = U_eval
            L3 = third_order_loss_fn(model, batch, batch_key, ref_model, u_H, k, precomputed_3rd=precomputed_3rd)
    else:
        L0, L1 = value_and_first_order_loss_fn(model, batch)

        if variant not in ["value", "1st"]:
            (L2, iter_data) = second_order_loss_fn(
                model,
                batch,
                batch_key,
                ref_model,
                dirs_per_x,
                Svals,
                variant,
                k,
                p,
                q,
                k_rand=k_rand,
                precomputed=precomputed_2nd,
            )

            if variant == "3rdBatchSVD":
                u_H = iter_data["directions"]
                L3 = third_order_loss_fn(model, batch, batch_key, ref_model, u_H, k, precomputed_3rd=precomputed_3rd)

    #### ---- combine losses ---- ####

    use_scale_norm = loss_scales is not None and normalize_loss_scales and learnable_loss_weights
    if use_scale_norm:
        L0 = L0 / loss_scales[0]
        if variant != "value":
            L1 = L1 / loss_scales[1]
        if variant not in ["value", "1st"]:
            L2 = L2 / loss_scales[2]
        if variant == "3rdBatchSVD":
            L3 = L3 / loss_scales[3]

        if variant == "value":
            w_L0, w_L1, w_L2, w_L3 = 1.0, 0.0, 0.0, 0.0
        elif variant == "1st":
            w_L0, w_L1, w_L2, w_L3 = 0.5, 0.5, 0.0, 0.0
        elif variant == "3rdBatchSVD":
            w_L0, w_L1, w_L2, w_L3 = 0.25, 0.25, 0.25, 0.25
        else:
            w_L0, w_L1, w_L2, w_L3 = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0
    else:
        # structural base-weights accounting for constrained scalar entries per order
        d = ref_model.n_dims
        k_eff = min(k, d)
        k_2nd = (
            min(k_eff + max(k_rand, 0), d)
            if variant in ("batchSVD", "3rdBatchSVD", "pcady", "streaming")
            else k_eff
        )
        w_L0 = 1.0
        w_L1 = float(d)
        is_full_scale_l2 = variant == "fullHessian" or (fused_2nd is not None and fused_2nd[3] is not None)
        w_L2 = float(d * (d + 1) / 2) if is_full_scale_l2 else float(2 * k_2nd * d - k_2nd**2)
        w_L3 = float(6 * (k_eff**2))
        c = w_L0
        if variant not in ["value"]:
            c = w_L0 + w_L1
        if variant not in ["value", "1st"]:
            c += w_L2
        if variant == "3rdBatchSVD":
            c += w_L3
        w_L0 /= c
        w_L1 /= c
        w_L2 /= c
        w_L3 /= c
   
    if not learnable_loss_weights:
        if variant == "value":
            total = L0
            iter_data["eff_w_norm"] = [1, 0, 0, 0]
            return total, iter_data
        elif variant == "1st":
            total = w_L0*L0 + w_L1*L1
            iter_data["eff_w_norm"] = [w_L0, w_L1, 0, 0]
            return total, iter_data
        elif variant == "3rdBatchSVD":
            total = w_L0*L0 + w_L1*L1 + w_L2*L2 + w_L3*L3
            iter_data["eff_w_norm"] = [w_L0, w_L1, w_L2, w_L3]
            return total, iter_data
        else:
            total = w_L0*L0 + w_L1*L1 + w_L2*L2
            iter_data["eff_w_norm"] = [w_L0, w_L1, w_L2, 0]
            return total, iter_data


    # learnable loss weights
    L1 = L1 if not variant == "value" else 0.0
    L2 = L2 if variant not in ["value", "1st"] else 0.0
    L3 = L3 if variant == "3rdBatchSVD" else 0.0
    loss_vec = jnp.array([L0, L1, L2, L3])

    if variant == "value":
        active_mask = jnp.array([1, 0, 0, 0])
    elif variant == "1st":
        active_mask = jnp.array([1, 1, 0, 0])
    elif variant == "3rdBatchSVD":
        active_mask = jnp.array([1, 1, 1, 1])
    else:
        active_mask = jnp.array([1, 1, 1, 0])

    # use base-weights and modulate with learnable uncertainties
    base_weights = jnp.array([w_L0, w_L1, w_L2, w_L3])

    total, total_weights = weighted_model.uw.combine(loss_vec, base_weights, active_mask)

    weights_normalized = total_weights / (jnp.sum(total_weights) + 1e-12)

    iter_data["eff_w_norm"] = weights_normalized

    return total, iter_data







def make_train_step(
    ref_model: ReferenceModel,
    optim,
    batch_size: int,
    variant: str,
    k: int,
    p: int,
    q: int,
    learnable_loss_weights: bool = True,
    do_approx_metrics: bool = False,
    k_rand: int = 1,
    normalize_loss_scales: bool = True,
):
    """
    Create a JIT-compiled training step function, closing over all static parameters.
    """
    d = ref_model.n_dims
    k_eff = min(k, d)
    n_rand = min(max(k_rand, 0), d - k_eff)
    use_rb_online = (variant in ("batchSVD", "3rdBatchSVD") and n_rand > 0) or (variant == "pcady")
    use_scale_norm = normalize_loss_scales and learnable_loss_weights
    ref_fn = ref_model.reference_fn()

    @eqx.filter_jit
    def train_step(
        weighted_model: WeightedSurrogate,
        sketch: StreamingHessianSketch | None,
        opt_state: PyTree,
        batch_key: PRNGKeyArray,
        subspace_state: OnlineSubspaceState | None,
        scales_ema: Array,
        step_idx: Array,
    ) -> Tuple[WeightedSurrogate, PyTree, jnp.ndarray, dict, StreamingHessianSketch | None, OnlineSubspaceState | None, Array, Array]:
        # Split into disjoint PRNG streams for sampling, sketching/probing, target AD/MC, and 3rd-order
        k_sample, k_sketch, k_target, k_3rd = jrandom.split(batch_key, 4)
        x_sampled = ref_model.sample_inputs(k_sample, batch_size)

        sketch_dirs = None
        sketch_svals = None
        if variant == "streaming":
            if sketch is None:
                raise ValueError("sketch must be provided for 'streaming' variant")
            x_for_sketch = x_sampled if x_sampled is not None else ref_model.sample(k_sample, batch_size, order=1).x
            sketch, sketch_dirs, sketch_svals = sketch.update_batch(x_for_sketch, k_sketch)

        fused_2nd = None
        precomputed_2nd = None
        precomputed_3rd = None
        approx_metrics_ref = None
        used_online_rb = False

        c0_b = jnp.array(0.0)
        c1_b = jnp.array(0.0)
        c2_b = jnp.array(0.0)
        c3_b = jnp.array(0.0)

        if x_sampled is not None and variant not in ("perXSVD", "streaming") and (
            variant in ("value", "1st", "random", "fullHessian") or use_rb_online
        ):
            if variant == "value":
                keys_mc = jrandom.split(k_target, batch_size)
                y = vmap(ref_fn)(x_sampled, keys_mc)
                dy = jnp.zeros_like(x_sampled)
                batch = DifferentialData(order=1, x=x_sampled, y=y, dy=dy)
                c0_b = jnp.var(y)
            elif variant == "1st":
                keys_mc = jrandom.split(k_target, batch_size)
                y, dy = vmap(jax.value_and_grad(ref_fn))(x_sampled, keys_mc)
                batch = DifferentialData(order=1, x=x_sampled, y=y, dy=dy)
                c0_b = jnp.var(y)
                c1_b = jnp.mean(dy**2)
            elif use_rb_online:
                used_online_rb = True
                if subspace_state is None:
                    raise ValueError("subspace_state must be provided for online RB direction selection")
                dirs = append_orthogonal_random_directions_per_sample(
                    subspace_state.U,
                    batch_size=batch_size,
                    k_rand=n_rand,
                    key=k_sketch,
                )
                y, dy, target_hvps = value_grad_and_hvp_batch_per_input(
                    f=ref_fn,
                    inputs=x_sampled,
                    directions=dirs,
                    batch_key=k_target,
                )
                batch = DifferentialData(order=1, x=x_sampled, y=y, dy=dy)
                if n_rand > 0:
                    rb_weights_sq = jnp.concatenate([jnp.ones(k_eff), jnp.full(n_rand, (d - k_eff) / n_rand)])
                    c2_b = jnp.sum((target_hvps**2) * rb_weights_sq[None, :, None]) / (batch_size * d * d)
                else:
                    rb_weights_sq = None
                    c2_b = jnp.mean(target_hvps**2)
                c0_b = jnp.var(y)
                c1_b = jnp.mean(dy**2)
                U_eval = subspace_state.U
                fused_2nd = (dirs, target_hvps, True, rb_weights_sq, U_eval)
            else:
                if variant == "random":
                    dirs = generate_random_vectors((k_eff, d), key=k_sketch, normalize=True)
                else:
                    dirs = jnp.eye(d)
                y, dy, target_hvps = value_grad_and_hvp_batch(
                    f=ref_fn,
                    inputs=x_sampled,
                    directions=dirs,
                    batch_key=k_target,
                )
                batch = DifferentialData(order=1, x=x_sampled, y=y, dy=dy)
                c0_b = jnp.var(y)
                c1_b = jnp.mean(dy**2)
                c2_b = jnp.mean(target_hvps**2)
                U_eval = dirs
                fused_2nd = (dirs, target_hvps, False, None, U_eval)
        else:
            batch = ref_model.sample(k_sample, batch_size, order=1)
            c0_b = jnp.var(batch.y)
            if variant != "value":
                c1_b = jnp.mean(batch.dy**2)
            if variant not in ["value", "1st"]:
                precomputed_2nd = compute_second_order_targets(
                    batch=batch,
                    key=k_sketch,
                    ref_model=ref_model,
                    streaming_dirs=sketch_dirs,
                    variant=variant,
                    k=k,
                    p=p,
                    q=q,
                    k_rand=k_rand,
                    target_key=k_target,
                )
                c2_b = jnp.mean(precomputed_2nd[2] ** 2)
                U_eval = precomputed_2nd[3]["directions"]

        if variant not in ["value", "1st"] and variant != "fullHessian" and do_approx_metrics:
            if variant == "perXSVD":
                approx_metrics_ref = approx_metrics_per_x(
                    fn=ref_fn,
                    x=batch.x,
                    dirs_per_x=U_eval,
                    batch_key=k_target,
                )
            else:
                approx_metrics_ref = approx_metrics(
                    fn=ref_fn,
                    x=batch.x,
                    U_dirs=U_eval,
                    batch_key=k_target,
                )

        if variant == "3rdBatchSVD":
            precomputed_3rd = compute_third_order_targets(batch.x, k_3rd, ref_model, U_eval, k)
            c3_b = jnp.mean(precomputed_3rd[2] ** 2)

        batch_scales = jnp.array([c0_b, c1_b, c2_b, c3_b])
        has_signal = batch_scales > 0.0
        alpha_s = jnp.where(scales_ema == 0.0, 1.0, 0.05)
        scales_new = jnp.where(has_signal, (1.0 - alpha_s) * scales_ema + alpha_s * batch_scales, scales_ema)
        safe_scales = jnp.where(scales_new > 1e-10, scales_new, 1.0)
        loss_scales = jax.lax.stop_gradient(safe_scales) if use_scale_norm else jnp.ones(4)

        # total loss and gradients (differentiates strictly through surrogate & UncertaintyWeighter)
        (loss_value, iteration_data), grads = eqx.filter_value_and_grad(
            total_loss_fn, has_aux=True
        )(
            weighted_model,
            batch,
            k_3rd,
            ref_model,
            sketch_dirs,
            sketch_svals,
            variant,
            k,
            p,
            q,
            learnable_loss_weights,
            do_approx_metrics,
            k_rand,
            precomputed_2nd,
            precomputed_3rd,
            loss_scales,
            normalize_loss_scales,
            fused_2nd,
        )
        if approx_metrics_ref is not None:
            iteration_data = {**iteration_data, "approximation metrics ref": approx_metrics_ref}

        # optimizer step
        updates, opt_state = optim.update(grads, opt_state, weighted_model)
        weighted_model = eqx.apply_updates(weighted_model, updates)

        # Lagged online subspace update using already-computed reference HVPs or gradients
        if used_online_rb:
            if variant in ("batchSVD", "3rdBatchSVD"):
                subspace_state = update_online_hessian_subspace(
                    subspace_state,
                    target_hvps=target_hvps,
                    dirs_seed=dirs[0],
                    k=k_eff,
                    n_rand=n_rand,
                )
            elif variant == "pcady":
                subspace_state = update_online_pca_subspace(
                    subspace_state,
                    dy=dy,
                    dirs_seed=dirs[0],
                    k=k_eff,
                )

        return weighted_model, opt_state, loss_value, iteration_data, sketch, subspace_state, scales_new, step_idx + 1

    return train_step






def train(
    model: eqx.nn.MLP,
    test_data: DifferentialData,
    optim: optax.GradientTransformation,
    n_epochs: int,
    n_batches_per_epoch: int,
    batch_size: int,
    ref_model: ReferenceModel,
    sketch: StreamingHessianSketch | None,
    variant: str,
    k: int,
    p: int,
    q: int,
    learnable_loss_weights: bool = True,
    do_approx_metrics: bool = False,
    do_test_eval: bool = True,
    k_rand: int = 1,
    normalize_loss_scales: bool = True,
) -> Tuple[WeightedSurrogate, list[dict], StreamingHessianSketch | None, float]:
    """
    Train the model and evaluate on test data at the end of each epoch.
    """

    if do_test_eval and (test_data.dy is None or test_data.ddy is None):
        raise ValueError("\'test_data\' must contain at least first and second order derivatives for evaluation.")

    # wrap model with learnable loss weights    
    weighted_model = WeightedSurrogate(base=model)
    
    # setup training
    train_step = make_train_step(
        ref_model,
        optim,
        batch_size,
        variant,
        k,
        p,
        q,
        learnable_loss_weights,
        do_approx_metrics,
        k_rand=k_rand,
        normalize_loss_scales=normalize_loss_scales,
    )
    opt_state = optim.init(eqx.filter(weighted_model, eqx.is_array))
    d = ref_model.n_dims
    k_eff = min(k, d)
    n_rand = min(max(k_rand, 0), d - k_eff)
    use_rb_online = (variant in ("batchSVD", "3rdBatchSVD") and n_rand > 0) or (variant == "pcady")
    subspace_state = (
        init_online_subspace(d, k_eff, jrandom.fold_in(ref_model.key_train, 999))
        if use_rb_online
        else None
    )
    scales_ema = jnp.zeros(4)
    step_idx = jnp.array(0, dtype=jnp.int32)
    train_loss = jnp.zeros(1)
    n_steps = n_epochs * n_batches_per_epoch
    print(f"Training for {n_epochs} epochs with {n_batches_per_epoch} batches per epoch and batch size {batch_size}.")

    # initialize test errors
    y_error = dy_error = ddy_error = dddy_error = proj_hvp_rmse = jnp.nan

    # training
    duplicate_batch_keys_over_epochs = True
    if not duplicate_batch_keys_over_epochs:
        keys = jrandom.split(ref_model.key_train, n_steps)
    else:
        batch_keys = jrandom.split(ref_model.key_train, n_batches_per_epoch)
        keys = jnp.tile(batch_keys, (n_epochs, 1)).reshape(-1, 2)
    iteration_datas = []
    sum_batch_times = 0
    for i, batch_key in enumerate(keys):

        with jax.profiler.StepTraceAnnotation("Train Step", step_num=i):  

            # track execution time per batch / train step
            t0 = time.perf_counter()
            weighted_model, opt_state, train_loss, iteration_data, sketch, subspace_state, scales_ema, step_idx = train_step(
                weighted_model, sketch, opt_state, batch_key, subspace_state, scales_ema, step_idx
            )
            _ = jax.block_until_ready(train_loss)
            t1 = time.perf_counter()
            if i >= n_batches_per_epoch: # skip first two epochs for timing
                sum_batch_times += (t1 - t0)
                

        # evaluate on test data at end of each epoch
        if do_test_eval and i % n_batches_per_epoch == 0 and test_data.ddy is not None:
            epoch_stats = f"Finished epoch {int(i/n_batches_per_epoch)+1} | Train Loss: {train_loss:.5f}"    

                
            # 0th and 1st order errors
            test_pred_ys, test_pred_dys = vmap(jax.value_and_grad(weighted_model))(test_data.x)
            y_error = jnp.sqrt(mse(test_pred_ys, test_data.y))
            dy_error = jnp.sqrt(mse(test_pred_dys, test_data.dy))
                

            # 2nd order error comparing full hessians
            test_pred_ddys = vmap(jax.hessian(MakeScalar(weighted_model)))(test_data.x)
            test_pred_ddys = test_pred_ddys.reshape(test_data.ddy.shape)
            ddy_error = jnp.sqrt(mse(test_pred_ddys, test_data.ddy))
            if test_data.dddy is not None:
                # 3rd order error comparing full third derivative tensors
                test_pred_dddys = vmap(jax.jacfwd(jax.hessian(MakeScalar(weighted_model))))(test_data.x)
                test_pred_dddys = test_pred_dddys.reshape(test_data.dddy.shape)
                dddy_error = jnp.sqrt(mse(test_pred_dddys, test_data.dddy))
            else: dddy_error = .0


            # 2nd order error only in directions used in loss
            if not variant in ["value", "1st", "fullHessian"]:
        
                U = iteration_data["directions"]
                b = test_data.x.shape[0]
                d = ref_model.n_dims
                H_true = test_data.ddy.reshape(b, d, d)
                H_pred = test_pred_ddys.reshape(b, d, d)

                if variant in ("batchSVD", "random", "pcady", "3rdBatchSVD", "streaming"):
                    # batch-shared directions: U_norm  (k, d)
                    HU_true  = jnp.einsum('bij,kj->bki', H_true, U)   # (b, k, d)
                    HU_pred  = jnp.einsum('bij,kj->bki', H_pred, U)   # (b, k, d)

                elif variant == "perXSVD":
                    # per-input directions (b, k, d)
                    # normalize all directions
                    U_stack = U.reshape(-1, H_true.shape[-1])  # (b*k, d)
                    eps = 1e-12
                    U_stack = U_stack / (jnp.linalg.norm(U_stack, axis=1, keepdims=True) + eps)
                    # orthonormal basis spanning the same space
                    Q, _ = jnp.linalg.qr(U_stack.T)  
                    U_shared = Q.T    # (m, d) with m <= b*k
                    # project into shared basis
                    HU_true = jnp.einsum('bij,kj->bki', H_true, U_shared) # (b, m, d) 
                    HU_pred = jnp.einsum('bij,kj->bki', H_pred, U_shared) # (b, m, d)
                else:
                    HU_true = jnp.nan
                    HU_pred = jnp.nan
                # RMSE of projected HVPs
                proj_hvp_rmse = rmse(HU_pred, HU_true)

            # end epoch
            epoch_stats += f" | Test Value Loss: {y_error:.5f}"
            print(epoch_stats)
        
        # log per-batch iteration data
        iteration_data["test value loss"] = y_error
        iteration_data["test grad loss"] = dy_error
        iteration_data["test hess loss"] = ddy_error
        iteration_data["test t3 loss"] = dddy_error
        iteration_data["test proj hess loss"] = proj_hvp_rmse 
        iteration_data["train loss"] = train_loss
        iteration_datas.append(iteration_data)
        # end batch

    # end training loop
    avg_time_per_batch = sum_batch_times / (n_steps - n_batches_per_epoch)
    #print(f"Average execution time per batch: {avg_time_per_batch:.5f}s")

    return weighted_model, iteration_datas, sketch, avg_time_per_batch