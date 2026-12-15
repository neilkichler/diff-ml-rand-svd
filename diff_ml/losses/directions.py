import jax
import jax.numpy as jnp
from jax import random
import equinox as eqx

from jaxtyping import PRNGKeyArray

from diff_ml.utils import generate_random_vectors, safe_normalize_vectors
from diff_ml.ad import hvp_batch, hvp_batch_per_input, t3vp_batch, t3vp
from diff_ml.reference_models.reference_model_class import ReferenceModel

from dataclasses import replace 


# credit Neil Kichler
# apply PCA to first-order gradients of the reference model
def PCA_of_dydx_directions(dydx, kappa=0.95, normalize=True):
    """Compute principal directions of batch gradients dydx of shape (b, d)."""
    b, d = dydx.shape
    centered = dydx - jnp.mean(dydx, axis=0, keepdims=True)

    if d <= b:
        gram = jnp.matmul(centered.T, centered, precision=jax.lax.Precision.HIGHEST)  # (d, d)
        evals, evecs = jnp.linalg.eigh(gram)  # ascending
        evals = jnp.maximum(evals[::-1], 0.0)
        VT = evecs[:, ::-1].T                 # (d, d), strictly orthonormal rows
    else:
        _, S, VT = jnp.linalg.svd(centered, full_matrices=False)
        evals = S**2

    if normalize:
        pca_directions = VT
    else:
        pca_directions = jnp.sqrt(evals)[:, None] * VT

    # select PCs that account for kappa% of variance
    S_var = evals / (jnp.sum(evals) + 1e-12)
    eval_dir = (~(jnp.cumsum(S_var) > kappa)).at[0].set(True)
    k_dir = jnp.sum(eval_dir)

    return pca_directions, eval_dir, k_dir




def get_rand_SVD_directions(
    ref_model,
    f,
    x,
    k,
    key,
    oversampling_p=0,
    power_iteration_q=0,
    kappa=0.95,
    mc_key=None,
):
    """
    One-pass randomized sketch of the squared-Hessian (active-subspace) operator
    C_H = (1/m) sum_b H_f(x_b)^2 >= 0 using independent per-sample Gaussian probes.

    Using independent probes Omega_b in R^{d x s} per batch element yields m * s
    probes across the batch in a single HVP pass (s HVPs/sample instead of 2*s),
    avoids signed curvature cancellation in (1/m) sum_b H_f(x_b), and recovers
    the top-k Frobenius-optimal shared curvature directions.
    """
    b, d = x.shape
    s = min(max(k + oversampling_p, 1), d)
    k_probe, k_mc_default = jax.random.split(key)
    hvp_key = k_mc_default if mc_key is None else mc_key

    # Independent Gaussian probes per sample: (b, s, d)
    probes = jax.random.normal(k_probe, shape=(b, s, d))
    Z = hvp_batch_per_input(
        f=f,
        inputs=x,
        directions=probes,
        batch_key=hvp_key,
    )  # (b, s, d)

    # Optional power iteration with per-probe normalization for numerical stability
    for _ in range(power_iteration_q):
        Z = safe_normalize_vectors(Z, axis=-1)
        Z = hvp_batch_per_input(
            f=f,
            inputs=x,
            directions=Z,
            batch_key=hvp_key,
        )

    Z_flat = Z.reshape(-1, d)  # (b * s, d)
    n_probes = Z_flat.shape[0]

    if d <= n_probes:
        C_hat = jnp.matmul(Z_flat.T, Z_flat, precision=jax.lax.Precision.HIGHEST) / n_probes  # (d, d) symmetric PSD
        evals, evecs = jnp.linalg.eigh(C_hat)   # ascending
        evals = jnp.maximum(evals[::-1], 0.0)
        U = evecs[:, ::-1].T                    # (d, d), orthonormal rows
    else:
        _, svals, VT = jnp.linalg.svd(Z_flat, full_matrices=False)
        evals = (svals**2) / n_probes
        U = VT                                  # (n_probes, d), orthonormal rows

    S_var = evals / (jnp.sum(evals) + 1e-12)
    eval_dir = (~(jnp.cumsum(S_var) > kappa)).at[0].set(True)
    k_dir = jnp.sum(eval_dir)

    dirs = U[:k, :]  # (k, d), already orthonormal
    return dirs, eval_dir, k_dir, S_var


def mgs_rows(X, eps: float = 1e-12):
    """Two-pass Modified Gram-Schmidt orthonormalization of rows of X (m, d) in pure XLA."""
    m = X.shape[0]
    rows = []
    for i in range(m):
        v = X[i]
        for _ in range(2):
            for u in rows:
                v = v - jnp.dot(v, u) * u
        v = v / (jnp.linalg.norm(v) + eps)
        rows.append(v)
    return jnp.stack(rows, axis=0)


def sym_jacobi_eigh_small(A):
    """Pure-XLA exact symmetric eigensolver for small s x s matrices, returning descending (evals, evecs)."""
    s = A.shape[0]
    if s == 1:
        return jnp.array([A[0, 0]]), jnp.ones((1, 1), dtype=A.dtype)
    n_sweeps = 1 if s == 2 else 3
    D = A
    V = jnp.eye(s, dtype=A.dtype)
    for _ in range(n_sweeps):
        for p in range(s):
            for q in range(p + 1, s):
                app = D[p, p]
                aqq = D[q, q]
                apq = D[p, q]
                tau = (aqq - app) / (2.0 * apq + jnp.where(apq >= 0, 1e-30, -1e-30))
                t = jnp.where(
                    tau >= 0,
                    1.0 / (tau + jnp.sqrt(1.0 + tau * tau)),
                    -1.0 / (-tau + jnp.sqrt(1.0 + tau * tau)),
                )
                t = jnp.where(jnp.abs(apq) < 1e-15, 0.0, t)
                c = 1.0 / jnp.sqrt(1.0 + t * t)
                sn = t * c
                dp = D[:, p]
                dq = D[:, q]
                D = D.at[:, p].set(c * dp - sn * dq).at[:, q].set(sn * dp + c * dq)
                rp = D[p, :]
                rq = D[q, :]
                D = D.at[p, :].set(c * rp - sn * rq).at[q, :].set(sn * rp + c * rq)
                vp = V[:, p]
                vq = V[:, q]
                V = V.at[:, p].set(c * vp - sn * vq).at[:, q].set(sn * vp + c * vq)
    evals = jnp.diag(D)
    order = jnp.argsort(-evals)
    return evals[order], V[:, order]


def fast_top_k_eigh(C, V_init, k: int, n_power: int = 1):
    """
    Warm-started subspace iteration with Rayleigh-Ritz Jacobi eigensolver on C (d, d),
    avoiding cuSOLVER launch overhead for small k and small seed dimension s <= 8.
    """
    s = V_init.shape[0]
    if s > 8 or k > 8:
        _, evecs = jnp.linalg.eigh(C)
        return evecs[:, ::-1][:, :k].T

    Q = V_init
    for _ in range(n_power):
        W = jnp.matmul(Q, C, precision=jax.lax.Precision.HIGHEST)
        Q = mgs_rows(W)
    QC = jnp.matmul(Q, C, precision=jax.lax.Precision.HIGHEST)
    M = jnp.matmul(QC, Q.T, precision=jax.lax.Precision.HIGHEST)
    M = 0.5 * (M + M.T)
    _, eigvecs = sym_jacobi_eigh_small(M)
    U_all = jnp.matmul(eigvecs.T, Q, precision=jax.lax.Precision.HIGHEST)
    return U_all[:k, :]


def append_orthogonal_random_directions(U_k, k_rand: int, key: PRNGKeyArray, eps: float = 1e-12):
    """
    Augment orthonormal sketched directions U_k (k, d) with min(k_rand, d - k)
    fresh random unit directions orthonormalized in the orthogonal complement
    of span(U_k) to regularize null-space / residual curvature.
    """
    k, d = U_k.shape
    n_rand = min(max(k_rand, 0), d - k)
    if n_rand <= 0:
        return U_k

    R = jax.random.normal(key, shape=(n_rand, d))
    # Two-pass projection onto span(U_k)^perp for FP32 orthogonality on GPU
    for _ in range(2):
        proj = jnp.matmul(R, U_k.T, precision=jax.lax.Precision.HIGHEST)
        R = R - jnp.matmul(proj, U_k, precision=jax.lax.Precision.HIGHEST)

    if n_rand <= 4:
        Q_perp = mgs_rows(R, eps=eps)
        return jnp.concatenate([U_k, Q_perp], axis=0)
    Q_perp, _ = jnp.linalg.qr(R.T, mode="reduced")  # (d, n_rand)
    return jnp.concatenate([U_k, Q_perp.T], axis=0)      # (k + n_rand, d)


def append_orthogonal_random_directions_per_sample(
    U_k,
    batch_size: int,
    k_rand: int,
    key: PRNGKeyArray,
    eps: float = 1e-12,
):
    """
    Construct per-sample supervision bases [U_k; Q_{perp,i}] of shape (b, k + n_rand, d),
    drawing n_rand = min(k_rand, d - k) independent Haar-random orthonormal vectors in
    span(U_k)^perp for each batch element i.
    """
    k, d = U_k.shape
    n_rand = min(max(k_rand, 0), d - k)
    U_b = jnp.broadcast_to(U_k[None, :, :], (batch_size, k, d))
    if n_rand <= 0:
        return U_b

    R = jax.random.normal(key, shape=(batch_size, n_rand, d))
    for _ in range(2):
        proj = jnp.matmul(R, U_k.T, precision=jax.lax.Precision.HIGHEST)
        R = R - jnp.matmul(proj, U_k, precision=jax.lax.Precision.HIGHEST)

    if n_rand == 1:
        Q_perp = R / (jnp.linalg.norm(R, axis=-1, keepdims=True) + eps)
    elif n_rand <= 4:
        Q_perp = jax.vmap(lambda r: mgs_rows(r, eps=eps))(R)
    else:
        Q_perp = jnp.swapaxes(jax.vmap(lambda r: jnp.linalg.qr(r.T, mode="reduced")[0])(R), 1, 2)
    return jnp.concatenate([U_b, Q_perp], axis=1)


class OnlineSubspaceState(eqx.Module):
    """EMA curvature operator state for zero-extra-HVP lagged online subspace tracking."""
    U: jax.Array      # (k, d) orthonormal top-k directions
    C_ema: jax.Array  # (d, d) EMA of C_H = E[H^2] or C_g = Cov(grad f)
    step: jax.Array   # scalar int32 step counter


def init_online_subspace(d: int, k: int, key: PRNGKeyArray) -> OnlineSubspaceState:
    """Initialize an OnlineSubspaceState with random orthonormal top-k directions."""
    k_eff = min(k, d)
    R = jax.random.normal(key, shape=(k_eff, d))
    if k_eff <= 8:
        U0 = mgs_rows(R)
    else:
        Q, _ = jnp.linalg.qr(R.T, mode="reduced")
        U0 = Q.T
    return OnlineSubspaceState(
        U=U0,
        C_ema=jnp.zeros((d, d), dtype=R.dtype),
        step=jnp.array(0, dtype=jnp.int32),
    )


def update_online_hessian_subspace(
    state: OnlineSubspaceState,
    target_hvps,
    dirs_seed,
    k: int,
    n_rand: int,
    ema_beta: float = 0.1,
) -> OnlineSubspaceState:
    """
    Update EMA estimate of C_H = E[H^2] using stratified weighted target HVPs
    Z_i = H(x_i) U_{sup,i}^T with single-GEMM unbiased estimator C_hat = S^T S / b,
    then extract top-k eigenvectors via warm-started Rayleigh-Ritz iteration.
    """
    b, _, d = target_hvps.shape
    if n_rand > 0 and k < d:
        w_sqrt = jnp.concatenate([jnp.ones(k), jnp.full(n_rand, jnp.sqrt((d - k) / n_rand))])
        S = (target_hvps * w_sqrt[None, :, None]).reshape(-1, d)
    else:
        S = target_hvps.reshape(-1, d)
    C_batch = jnp.matmul(S.T, S, precision=jax.lax.Precision.HIGHEST) / b
    alpha = jnp.where(state.step == 0, 1.0, ema_beta)
    C_new = (1.0 - alpha) * state.C_ema + alpha * C_batch
    U_new = fast_top_k_eigh(C_new, dirs_seed, k=k, n_power=1)
    return OnlineSubspaceState(U=U_new, C_ema=C_new, step=state.step + 1)


def update_online_pca_subspace(
    state: OnlineSubspaceState,
    dy,
    dirs_seed,
    k: int,
    ema_beta: float = 0.1,
) -> OnlineSubspaceState:
    """
    Update EMA estimate of centered gradient covariance C_g = Cov(grad f),
    then extract top-k eigenvectors via warm-started Rayleigh-Ritz iteration.
    """
    b = dy.shape[0]
    g_centered = dy - jnp.mean(dy, axis=0, keepdims=True)
    C_batch = jnp.matmul(g_centered.T, g_centered, precision=jax.lax.Precision.HIGHEST) / b
    alpha = jnp.where(state.step == 0, 1.0, ema_beta)
    C_new = (1.0 - alpha) * state.C_ema + alpha * C_batch
    U_new = fast_top_k_eigh(C_new, dirs_seed, k=k, n_power=1)
    return OnlineSubspaceState(U=U_new, C_ema=C_new, step=state.step + 1)






def get_rand_SVD_directions_per_x(ref_model, f, X, k, key, oversampling_p=0, power_iteration_q=0, kappa=0.95):
    """
    Randomized SVD to get top k approximate singular directions of the Hessian of f for each point in X.
    """

    b, d = X.shape
    keys = jax.random.split(key, b)
    s = min(max(k + oversampling_p, 1), d)  # total number of sketch directions

    def single_sample_rand_svd(x, subkey):
        k_probe, k_mc = jax.random.split(subkey)
        sketch_directions = generate_random_vectors(shape=(s, d), key=k_probe, normalize=True)  # (s, d)

        # Hold k_mc fixed across sketching passes so power iterations and B act on the same MC realization
        Y = hvp_batch(f, x[None, :], sketch_directions, batch_key=k_mc)[0].T  # (d, s)

        for _ in range(power_iteration_q):
            Q_iter, _ = jnp.linalg.qr(Y)
            Y = hvp_batch(f, x[None, :], Q_iter.T, batch_key=k_mc)[0].T

        # orthonormalize Y
        Q, _ = jnp.linalg.qr(Y)  # (d, s)

        # project
        B = hvp_batch(
            f=f,
            inputs=x[None, :],
            directions=Q.T,
            batch_key=k_mc,
        )[0]  # (s, d)

        # SVD on B
        U_tilde, S, _ = jnp.linalg.svd(B, full_matrices=False)  # (s, s)

        # lift back
        U = jnp.matmul(Q, U_tilde, precision=jax.lax.Precision.HIGHEST).T  # (s, d)

        S_var = S**2 / (jnp.sum(S**2) + 1e-12)  # (s,)
        eval_dir = (~(jnp.cumsum(S_var) > kappa)).at[0].set(True)  # (s,)
        k_dir = jnp.sum(eval_dir)

        dirs = U[:k, :]  # truncate to top k (k, d), already orthonormal

        return dirs, eval_dir, k_dir, S_var
    

    # vmap over batch
    U_batch, eval_dir_batch, k_dir_batch, S_var_batch = jax.vmap(single_sample_rand_svd)(
        X, keys
    )  # U_batch: (b, k, d)
       # S_var_batch: (b, k)

    return U_batch, eval_dir_batch, k_dir_batch, S_var_batch


    





class StreamingHessianSketch(eqx.Module):
    key: PRNGKeyArray
    Q:  jnp.ndarray      # (d, r) orthonormal basis (replace Y)
    Omega: jnp.ndarray   # (d, r) fixed probes if you still want them
    k: int
    r: int
    ref_model: ReferenceModel
    eta: float          # update step size

    def __init__(self, ref_model, r, k, key, Q=None, Omega=None, C=None, eta=0.05):
        self.key = key; self.r = r; self.k = k; self.eta = eta
        d = ref_model.n_dims
        if Q is None:
            key, sk = random.split(key)
            Q0 = random.normal(sk, (d, r))
            self.Q, _ = jnp.linalg.qr(Q0)           # (d, r)
        else:
            self.Q = Q
        if Omega is None:
            key, sk = random.split(key)
            self.Omega = random.normal(sk, (d, r))  # optional
        else:
            self.Omega = Omega
        self.ref_model = ref_model



    def update_batch(self, X_batch, batch_key):
        
        # exploration part
        Omega_perp = self.Omega - self.Q @ (self.Q.T @ self.Omega)  # (d, r)
        dQ_exploration = hvp_batch(self.ref_model.reference_fn(), X_batch, Omega_perp.T, batch_key=batch_key)   # (b, r, d)
        dQ_exploration = jnp.mean(dQ_exploration, axis=0).T  # (d, r)
        dQ_exploration_perp = dQ_exploration - self.Q @ (self.Q.T @ dQ_exploration)  # (d, r)

        # exploitation part
        dQ_exploitation = hvp_batch(self.ref_model.reference_fn(), X_batch, self.Q.T, batch_key=batch_key)      # (b, r, d)
        dQ_exploitation = jnp.mean(dQ_exploitation, axis=0).T  # (d, r)
        dQ_exploitation_perp = dQ_exploitation - self.Q @ (self.Q.T @ dQ_exploitation)  # (d, r)
        
        # blend
        eps = 0.05
        dQ = dQ_exploitation_perp + eps * dQ_exploration_perp
    
        # update and re-orth
        Q_new = self.Q + self.eta * dQ
        Q_new, _ = jnp.linalg.qr(Q_new)
    
        sketch_new = replace(self, Q=Q_new)
        local_dirs, Svals = sketch_new.local_directions_batch(X_batch, batch_key)
        return sketch_new, local_dirs, Svals
    
    
    def local_directions_batch(self, X_batch, batch_key):
       
        # project H onto current basis for each sample
        Bs = hvp_batch(self.ref_model.reference_fn(), X_batch, self.Q.T, batch_key=batch_key)  # (b, r, d)
        # TODO potentially re-use a cached B from update_batch() with one step lag instead of recompute?

        B = jnp.mean(Bs, axis=0)  # (r, d)
        #jax.debug.print("B.shape {shape}", shape=B.shape)

        # SVD on B
        U_tilde, S, _ = jnp.linalg.svd(B, full_matrices=False) # (r, r)
        #jax.debug.print("U_tilde.shape {shape}", shape=U_tilde.shape)  

        # lift back
        U = self.Q @ U_tilde  # (d, r)
        U = U.T # (r, d)
        #jax.debug.print("U.shape {shape}", shape=U.shape)

        # truncate to top k (k, r)
        U = U[:self.k, :]  # (k, d)
        S_vals = S[:self.k]  # (k,)
        S_vals = S_vals**2 / jnp.sum(S**2)

        dirs = safe_normalize_vectors(U, axis=-1) # (k, d) take rows as directions

        return dirs, S_vals

        










@eqx.filter_jit
def get_3rd_rand_SVD_directions(ref_model, f, x, U_H, k, key):
    """
    Get top k approximate singular directions of the mode-one unfolding of the 3rd-order derivative Tensor of f averaged over points x.
    """

    d = ref_model.n_dims
    b = x.shape[0]
    
    # use U_H as guided sketch directions
    seed_dirs = U_H[:k, :]  # (k, d)
    
    n_rand = k
    key, subkey = jax.random.split(key)
    rand_v = jax.random.normal(subkey, (n_rand, d)) if n_rand > 0 else jnp.empty((0, d))
    key, subkey = jax.random.split(key)
    rand_w = jax.random.normal(subkey, (n_rand, d)) if n_rand > 0 else jnp.empty((0, d))
    sketch_directions_v = jnp.concatenate([seed_dirs, rand_v], axis=0)
    sketch_directions_w = jnp.concatenate([seed_dirs, rand_w], axis=0)

    # contract two modes of T with two sets of sketch directions
    Y = t3vp_batch(
        f=f,
        inputs=x, 
        v_dirs=sketch_directions_v,
        w_dirs=sketch_directions_w,
        batch_key=key
    ) # (b, r, r, d)

    #average over inputs to get E_x T(., v_i, w_j)
    Y = jnp.mean(Y, axis=0)  # (r, r, d)
    Y = jnp.transpose(Y, (2, 0, 1)) # (d, r, r)
    Y_flat = jnp.reshape(Y, (d, -1))  # (d, r*r)
    
    # orthprhonormal basis Q for range(Y)
    Q, _ = jnp.linalg.qr(Y_flat, mode="reduced") # (d, s) s = min(d, r*r) 
    #jax.debug.print("Q.shape {shape}", shape=Q.shape)
    s = Q.shape[1]

    keys = jax.random.split(key, b)
    # define energy function to rank directions in Q
    def one_energy(q):
        tvps = jax.vmap(lambda primal, key: t3vp(f, primal, q, q, key), in_axes=(0, 0))(x, keys)
        mean = jnp.mean(tvps, axis=0)  # (d,)
        return jnp.sum(mean**2)
    
    energies = jax.vmap(one_energy)(Q.T)  # (s,)
    ranked_indices = jnp.argsort(-energies)[:k]  # descending order
    U = Q[:, ranked_indices]  # (d, k)
    U = U.T  # (k, d)
    U = safe_normalize_vectors(U, axis=-1)
    return U, U  # return same for v and w directions


