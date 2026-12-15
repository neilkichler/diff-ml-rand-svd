"""
Algorithmic Differentiation utilities for Hessian-vector products and third-derivative-vector-vector products
"""
import jax
import jax.numpy as jnp
import equinox as eqx



def hvp(f, x, v, *f_args):
    """
    Compute Hessian-vector product: H(x) @ v
    Args:
        f: scalar-valued function f: R^d -> R
        x: input point x (d)
        v: direction vector  R^d
        f_args: optional arguments to f (key, parameters, ...)
    Returns:
        hvp: [d]
    """
    return jax.jvp(lambda x_: eqx.filter_grad(f)(x_, *f_args), (x,), (v,))[1]



# this is a version where we explicitly add a list of boolean values, indicating whether we should compute the hvp for that direction
def hvp_cond(f, x, v, eval_hvp):
    """
    Compute Hessian-vector product H(x) @ v iff eval_hvp == True, else return 0
    """                                   
    return jax.lax.cond(eval_hvp, lambda _: hvp(f, x, v), lambda _: jnp.zeros_like(v), None)




def hvp_batch(f, inputs, directions, batch_key=None):
    """
    Compute Hessian-vector products: H(x_i) @ v_j for all points into all directions
    Args:
        f: scalar-valued function f: R^d, key -> R  with optional key for stochastic functions
        inputs: [b, d]
        directions: [k, d]
        batch_key: PRNGKeyArray
    Returns:
        hvps: [b, k, d]
    """

    if batch_key is not None:
        b = inputs.shape[0]
        keys = jax.random.split(batch_key, b)

        def hvp_one_point(x, key):
            _, jvp_fn = jax.linearize(lambda x_: eqx.filter_grad(f)(x_, key), x)
            return jax.vmap(jvp_fn)(directions)  # (k, d)
        return jax.vmap(hvp_one_point, in_axes=(0, 0))(inputs, keys)  # (b, k, d)

    else:
        def hvp_one_point_(x):
            _, jvp_fn = jax.linearize(lambda x_: eqx.filter_grad(f)(x_), x)
            return jax.vmap(jvp_fn)(directions)  # (k, d)
        return jax.vmap(hvp_one_point_, in_axes=0)(inputs)  # (b, k, d)
    


def hvp_batch_cond(f, inputs, directions, eval_hvp):
    """
    Compute Hessian-vector products: H(x_i) @ v_j iff eval_hvp[j] == True
    Args:
        f: scalar-valued function f: R^d -> R
        inputs: [b, d]
        directions: [k, d]
        eval_hvp: [k] boolean array
    Returns:
        hvps: [b, k, d]
            where hvps[i, j] = np.zeros if eval_hvp[j] == False
    """
    def hvp_cond_fn(x, v, eval_hvp):
        return hvp_cond(f, x, v, eval_hvp)
    batched = eqx.filter_vmap(eqx.filter_vmap(hvp_cond_fn, in_axes=(0, None, None)), in_axes=(None, 0, 0))
    return jnp.transpose(batched(inputs, directions, eval_hvp), (1, 0, 2))



def hvp_batch_per_input(f, inputs, directions, batch_key=None):
    """
    Compute Hessian-vector products H(x_i) @ v_{i,j} for each input x_i and its own set of k directions v_{i,j}.
    Args:
        f: scalar-valued function f: R^d, key -> R with optional key for stochastic functions
        inputs: [b, d]
        directions: [b, k, d]
    Returns:
        hvps: [b, k, d]
    """
    if batch_key is not None:
        b = inputs.shape[0]
        keys = jax.random.split(batch_key, b)

        def hvp_one_point(x, v_is, key):
            _, jvp_fn = jax.linearize(lambda x_: eqx.filter_grad(f)(x_, key), x)
            return jax.vmap(jvp_fn)(v_is)  # (k, d)
        return jax.vmap(hvp_one_point, in_axes=(0, 0, 0))(inputs, directions, keys)  # (b, k, d)

    else:
        def hvp_one_point_(x, v_is):
            _, jvp_fn = jax.linearize(lambda x_: eqx.filter_grad(f)(x_), x)
            return jax.vmap(jvp_fn)(v_is)  # (k, d)
        return jax.vmap(hvp_one_point_, in_axes=(0, 0))(inputs, directions)  # (b, k, d)


def value_grad_and_hvp_batch(f, inputs, directions, batch_key=None):
    """
    Compute (value, gradient, HVPs) in a single fused forward+reverse+JVP pass
    for shared directions of shape (k, d).
    """
    if batch_key is not None:
        b = inputs.shape[0]
        keys = jax.random.split(batch_key, b)

        def one_point(x, key):
            (y, dy), jvp_fn = jax.linearize(lambda x_: eqx.filter_value_and_grad(f)(x_, key), x)
            _, hvps = jax.vmap(jvp_fn)(directions)  # (k, d)
            return y, dy, hvps

        return jax.vmap(one_point, in_axes=(0, 0))(inputs, keys)
    else:
        def one_point_(x):
            (y, dy), jvp_fn = jax.linearize(eqx.filter_value_and_grad(f), x)
            _, hvps = jax.vmap(jvp_fn)(directions)  # (k, d)
            return y, dy, hvps

        return jax.vmap(one_point_, in_axes=0)(inputs)


def value_grad_and_hvp_batch_per_input(f, inputs, directions, batch_key=None):
    """
    Compute (value, gradient, HVPs) in a single fused forward+reverse+JVP pass
    for per-input directions of shape (b, k, d).
    """
    if batch_key is not None:
        b = inputs.shape[0]
        keys = jax.random.split(batch_key, b)

        def one_point(x, v_is, key):
            (y, dy), jvp_fn = jax.linearize(lambda x_: eqx.filter_value_and_grad(f)(x_, key), x)
            _, hvps = jax.vmap(jvp_fn)(v_is)  # (k, d)
            return y, dy, hvps

        return jax.vmap(one_point, in_axes=(0, 0, 0))(inputs, directions, keys)
    else:
        def one_point_(x, v_is):
            (y, dy), jvp_fn = jax.linearize(eqx.filter_value_and_grad(f), x)
            _, hvps = jax.vmap(jvp_fn)(v_is)  # (k, d)
            return y, dy, hvps

        return jax.vmap(one_point_, in_axes=(0, 0))(inputs, directions)
    


def t3vp(f, x, v, w, *f_args):
    """
    Third-derivative with two directions
    Args:
        f: scalar-valued function f: R^d, key -> R with optional key for stochastic functions
        x: input point x (d)
        v: direction vector  (d)
        w: direction vector  (d)
        f_args: optional arguments to f (key, parameters, ...)
    Returns:
        tvp: [d]
    """
    def f_wrapper(x_):
        return f(x_, *f_args)
    # g(x) = D_w f(x) (scalar)
    def g(x_):
        return jax.jvp(f_wrapper, (x_,), (w,))[1]
    # h(x) = D_v g(x) = D_v D_w f(x) (scalar)
    def h(x_):
        return jax.jvp(g, (x_,), (v,))[1]
    
    # return D h(x) (d)
    return eqx.filter_grad(h)(x)



def t3vp_batch(f, inputs, v_dirs, w_dirs, batch_key=None):
    """
    Third derivative with two directions, batched over inputs and directions
    Args:
        f: scalar-valued function f: R^d, key -> R with optional key for stochastic functions
        inputs: [b, d]
        v_dirs: [k, d]
        w_dirs: [k, d]
        key: PRNGKeyArray
    Returns:
        tvps: [b, k, k, d]
    """

    if batch_key is not None:
        b = inputs.shape[0]
        keys = jax.random.split(batch_key, b)

        def t3vp_vw_key(x, v, w, key):
            return t3vp(f, x, v, w, key)

        # map over inputs (b) and v (k) and w (k)
        batched = eqx.filter_vmap(                        # over v
                        eqx.filter_vmap(                      # over w
                            eqx.filter_vmap(t3vp_vw_key,          # over inputs and their keys
                            in_axes=(0, None, None, 0)), 
                        in_axes=(None, None, 0, None)),
                  in_axes=(None, 0, None, None))
        # result shape: [k, k, b, d]
        out = batched(inputs, v_dirs, w_dirs, keys)
        return jnp.transpose(out, (2, 0, 1, 3))           # [b, k, k, d]

    else:
        def t3vp_vw(x, v, w):
            return t3vp(f, x, v, w)

        # map over inputs (b) and v (k) and w (k)
        batched = eqx.filter_vmap(                        # over v
                        eqx.filter_vmap(                      # over w
                            eqx.filter_vmap(t3vp_vw,             # over inputs
                            in_axes=(0, None, None)),  
                        in_axes=(None, None, 0)),
                   in_axes=(None, 0, None))
        # result shape: [k, k, b, d]
        out = batched(inputs, v_dirs, w_dirs)
        return jnp.transpose(out, (2, 0, 1, 3))           # [b, k, k, d]