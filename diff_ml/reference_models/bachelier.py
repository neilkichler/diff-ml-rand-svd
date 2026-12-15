import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy.stats as jstats

from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray, ScalarLike

from diff_ml.reference_models.reference_model_class import ReferenceModel
from diff_ml.utils import rmse
from diff_ml.typing import DifferentialData, Scalar

from functools import partial
import matplotlib.pyplot as plt



"""
TODO

credit: Neil Kichler
"""


class EuropeanPayoff:
    @staticmethod
    def call(maturity_prices: Float[ArrayLike, " n"], strike_prices: Float[ScalarLike, ""]) -> Float[Array, " n"]:
        return jnp.maximum(jnp.subtract(maturity_prices, strike_prices), 0.0)
    @staticmethod
    def put(maturity_prices: Float[ArrayLike, " n"], strike_prices: Float[ScalarLike, ""]) -> Float[Array, " n"]:
        return jnp.maximum(jnp.subtract(strike_prices, maturity_prices), 0.0)
    @staticmethod
    def smoothed_call(
        maturity_prices: Float[ArrayLike, " n"],
        strike_prices: Float[ScalarLike, ""],
        eps = 0.1,
    ) -> Float[Array, " n"]:
        """
        C^3 smoothed payoff.
        - For S <= K - eps:          0
        - For S >= K + eps:          S - K
        - For |S - K| < eps:         polynomial bridge
        """
        S = jnp.asarray(maturity_prices)
        K = jnp.asarray(strike_prices)
        eps = jnp.asarray(eps)

        t = S - K  # distance to strike
        u = t / eps  # normalized in [-1, 1] inside the bridge

        # polynomial r(u) on (-1, 1):
        # r(u) = u^6/32 - 5 u^4/32 + 15 u^2/32 + u/2 + 5/32
        r = (
            (u**6 - 5.0 * u**4 + 15.0 * u**2) / 32.0
            + 0.5 * u
            + 5.0 / 32.0
        )

        inner = eps * r
        zero = jnp.zeros_like(t)
        linear = t  # == (S - K)

        return jnp.where(
            t <= -eps,
            zero,
            jnp.where(t >= eps, linear, inner),
        )

def generate_correlation_matrix(key: PRNGKeyArray, n_samples: int) -> Array:
    """TODO: ."""
    data = jrandom.uniform(key, shape=(2 * n_samples, n_samples), minval=-1.0, maxval=1.0)
    covariance = data.T @ data
    inv_vols = jnp.diag(1.0 / jnp.sqrt(jnp.diagonal(covariance)))
    return jnp.linalg.multi_dot([inv_vols, covariance, inv_vols])



class Bachelier(ReferenceModel):
    """Bachelier model.

    References:
        https://en.wikipedia.org/wiki/Bachelier_model

        https://iwasawa.us/normal.pdf

    Attributes:
        key: a key for the random number generator of jax.
        n_dims: number of dimensions. A dimension usually corresponds to an asset price.
        weights: an array of weights indicating the importance
            of each dimension of the spots, i.e. the weight of the asset in the basket.
        t_exposure: the start time you get exposed to the option.
        t_maturity: the time the option will expire, i.e. reach its maturity.
        strike_price: the strike price, often refered to as $K$.
        vol_mult: the volatility multiplier. If above 1, more data will be generated on the wings.
        vol_basket: the volatility of the basket. Used to normalize the volatilities.
    """

    key_test: PRNGKeyArray
    key_train: PRNGKeyArray
    n_dims: int
    basket_dim: int
    weights: Float[Array, "basket_dim"]
    cov: Float[Array, "basket_dim basket_dim"]
    chol: Float[Array, "basket_dim basket_dim"]
    n_paths_per_label: int

    t_exposure: float = 1.0
    t_maturity: float = 2.0
    strike_price: float = 1.10
    vol_mult: float = 1.5
    vol_basket: float = 0.2
    use_antithetic: bool = True
    was_normalized: bool = False


    def __init__(self, key, basket_dim, weights, n_paths_per_label):
        
        if basket_dim != len(weights):
            val = f"Mismatch in number of dimensions ({basket_dim}) and number of weights ({weights}) given."
            raise ValueError(val)

        self.key_test, self.key_train = jax.random.split(key, 2)
        self.basket_dim = basket_dim
        self.un_flattened_shape = [basket_dim]

        # scale weights to sum up to 1
        self.weights = weights / jnp.sum(weights)
        self.n_dims = basket_dim

        self.n_paths_per_label = n_paths_per_label


        # fix cov once
        key, subkey = jrandom.split(self.key_train)
        correlated_samples = generate_correlation_matrix(subkey, self.n_dims)
        # generate random volatilities
        key, subkey = jrandom.split(key)
        vols = jrandom.uniform(subkey, shape=(self.n_dims,), minval=5.0, maxval=50.0)
        # W.l.o.g., normalize the volatilities for a given volatility of the basket.
        # It makes plotting the data more convenient.
        normalized_vols = (self.weights * vols).reshape((-1, 1))
        v = jnp.sqrt(jnp.linalg.multi_dot([normalized_vols.T, correlated_samples, normalized_vols]).reshape(1))
        vols = vols * self.vol_basket / v
        diag_v = jnp.diag(vols)
        self.cov = jnp.linalg.multi_dot([diag_v, correlated_samples, diag_v])
        self.chol = jnp.linalg.cholesky(self.cov) * jnp.sqrt(self.t_maturity - self.t_exposure)
        
   
   
   
    @staticmethod
    def payoff(
        xs: Float[Array, "n_samples n_dims"],
        paths: Float[Array, "n_samples n_dims"],
        weights: Float[Array, " n_dims"],
        strike_price: Float[ScalarLike, ""],
    ) -> Float[Array, " n_samples"]:
        """TODO: ."""
        spots_end = xs + paths
        baskets_end = jnp.dot(spots_end, weights)
        pay = EuropeanPayoff.smoothed_call(baskets_end, strike_price)
        return pay

    @staticmethod
    def antithetic_payoff(
        xs: Float[Array, "n_samples n_dims"],
        paths: Float[Array, "n_samples n_dims"],
        weights: Float[Array, " n_dims"],
        strike_price: Float[ScalarLike, ""],
    ) -> Float[Array, " n_samples"]:
        """TODO: ."""
        spots_end_a = xs + paths
        baskets_end_a = jnp.dot(spots_end_a, weights)
        pay_a = EuropeanPayoff.smoothed_call(baskets_end_a, strike_price)

        spots_end_b = xs - paths
        baskets_end_b = jnp.dot(spots_end_b, weights)
        pay_b = EuropeanPayoff.smoothed_call(baskets_end_b, strike_price)

        pay = 0.5 * (pay_a + pay_b)
        return pay
    


    def analytic_basket_price_single_x(self, x, key) -> Scalar:
        """
        Analytic basket price for a single input x. No randomness/key used.
        """
        basket = jnp.dot(x, self.weights).reshape((-1, 1))
        time_to_maturity = self.t_maturity - self.t_exposure
        price = Bachelier.Call.price(
                        spot =basket,
                       strike=self.strike_price,
                       vol=self.vol_basket,
                       t=time_to_maturity
                )
        price = price.reshape((-1,))
        return price[0]
        
        

    def simulated_basket_price_single_x(self, x, key, n_paths) -> Scalar:
        """
        Simulate the basket price for a single input x using MC with n_paths paths.
        """
        x = jnp.asarray(x)

        # simulations using precomputed Cholesky factor of cov * (t_maturity - t_exposure)
        normal_samples = jrandom.normal(key, shape=(n_paths, self.n_dims))
        paths = normal_samples @ self.chol.T
        
        
        if self.use_antithetic:
            payoff_fn = Bachelier.antithetic_payoff
        else:
            payoff_fn = Bachelier.payoff
       
        payoff_fn = partial(payoff_fn, weights=self.weights, strike_price=self.strike_price)
        
        payoffs = payoff_fn(x[jnp.newaxis, :], paths)
    
        return jnp.mean(payoffs, axis=0)
    


    

    def reference_fn(self):
        """
        Returns either the analytic or simulated basket price function, depending on n_paths_per_label.
        """
        if self.n_paths_per_label <= 0:
            return self.analytic_basket_price_single_x 
        else:
            return partial(self.simulated_basket_price_single_x, n_paths=self.n_paths_per_label)
        




    def sample_inputs(self, key: PRNGKeyArray, n_samples: int) -> Array:
        """Sample initial forward vectors x of shape (n_samples, n_dims)."""
        spots_0 = jnp.repeat(1.0, self.n_dims)
        t_delta = self.t_maturity - self.t_exposure
        chol_0 = self.chol * self.vol_mult * jnp.sqrt(self.t_exposure / t_delta)
        normals_x = jrandom.normal(key, shape=(n_samples, self.n_dims))
        return spots_0 + normals_x @ chol_0.T

    def sample(self, key:PRNGKeyArray, n_samples:int, order=1) -> DifferentialData:
        """
        Sample n_samples inputs and return the corresponding (analytic or MC) outputs and derivatives up to the specified order.
        """
        key, subkey = jrandom.split(key)
        x = self.sample_inputs(subkey, n_samples)

        keys = jrandom.split(key, n_samples)
        value_and_grad_fn = jax.vmap(jax.value_and_grad(self.reference_fn()))
        y, dy = value_and_grad_fn(x, keys)
        

        return DifferentialData(
            order = order,
            x = x,
            y = y,
            dy = dy,
            ddy = jax.vmap(jax.jacfwd(jax.grad(self.reference_fn())))(x, keys) if order >=2 else None,
            dddy = jax.vmap(jax.jacfwd(jax.jacfwd(jax.grad(self.reference_fn()))))(x, keys) if order >=3 else None
        )
    



    def get_test_set(self, n_samples:int, order:int) -> DifferentialData:
        return self.analytic(n_samples, order=order)



    def analytic(self, n_samples, minval=0.0, maxval=2, order=2) -> DifferentialData:
        """
        Generate a set of analytically derived samples, prices, and derivatives for the Bachelier model.
        """

        # adjust lower and upper for dimension
        adj = 1 + 0.5 * jnp.sqrt((self.n_dims - 1) * (maxval - minval) / 12)
        adj_lower = 1.0 - (1.0 - minval) * adj
        adj_upper = 1.0 + (maxval - 1.0) * adj
        # draw random spots within range
        self.key_test, subkey = jrandom.split(self.key_test)
        spots = jrandom.uniform(subkey, shape=(n_samples, self.n_dims), minval=adj_lower, maxval=adj_upper)
        
        baskets = jnp.dot(spots, self.weights).reshape((-1, 1))
        time_to_maturity = self.t_maturity - self.t_exposure
        
        prices = Bachelier.Call.price(baskets, self.strike_price, self.vol_basket, time_to_maturity)
        prices = prices.reshape((-1,))
        
        # in analytical solution we directly compute greeks w.r.t. the basket price
        deltas = Bachelier.Call.delta(baskets, self.strike_price, self.vol_basket, time_to_maturity)
        deltas = deltas @ self.weights.reshape((1, -1)) # (batch, d) 
        
        gammas = None
        speeds = None
        if order >= 2:
            gammas = Bachelier.Call.gamma(baskets, self.strike_price, self.vol_basket, time_to_maturity)
            w2 = jnp.outer(self.weights, self.weights)
            gammas = gammas.reshape(-1, 1, 1) * w2 # (batch, d, d)
        if order >= 3:
            speeds = Bachelier.Call.speed(baskets, self.strike_price, self.vol_basket, time_to_maturity)
            w3 = jnp.einsum('i,j,k->ijk', self.weights, self.weights, self.weights)  
            speeds = speeds.reshape(-1, 1, 1, 1) * w3      # (batch, d, d, d)
        if order >= 4:
            raise ValueError("Differential Data for order >= 4 not supported")

        return DifferentialData(
            order = order,
            x = spots,
            y = prices,
            dy = deltas,
            ddy = gammas,
            dddy = speeds
        ) 





    # Credit Neil Kichler
    class Call:
        """Analytic solutions to price and greeks (delta, gamma, vega) of call option on Bachelier."""

        @staticmethod
        def price(spot, strike, vol, t):
            r"""Analytical solution to the undiscounted call option price.

            As in equation (3) of https://arxiv.org/pdf/2104.08686.pdf.

            Args:
                spot: the spot price, also denoted as $S_0$.
                strike: an array of strike prices, also denoted as $K$.
                vol: volatility, also denoted as $\sigma_N$.
                t: time to maturity, also denoted as $T - t$ or $T$.


            Returns:
                TODO
            """
            #print("got spot shape: ", spot.shape)
            
            sqrt_t = jnp.sqrt(t)
            d = (spot - strike) / (vol * sqrt_t)
            normal_cdf_d = jstats.norm.cdf(d)
            normal_pdf_d = jstats.norm.pdf(d)
            price = vol * sqrt_t * (d * normal_cdf_d + normal_pdf_d)
            #print("shape call.price: ", price.shape)
            return price

        @staticmethod
        def delta(spot, strike, vol, t) -> Array:
            r"""Analytical delta.

            The delta is the derivative of the price sensitivity w.r.t. the spot price.

            As in 5.1 of https://arxiv.org/pdf/2104.08686.pdf.

            Args:
                spot: the spot price, also denoted as $S_0$.
                strike: an array of strike prices, also denoted as $K$.
                vol: volatility, also denoted as $\sigma_N$.
                t: time to maturity, also denoted as $T - t$ or $T$.


            Returns:
                TODO
            """
            d = (spot - strike) / (vol * jnp.sqrt(t))
            return jstats.norm.cdf(d)

        @staticmethod
        def gamma(spot, strike, vol, t) -> Array:
            r"""Analytical gamma.

            The gamma is the 2nd-order derivative of the price
            sensitivity w.r.t. the spot price.

            As in 5.1 of https://arxiv.org/pdf/2104.08686.pdf.

            Args:
                spot: the spot price, also denoted as $S_0$.
                strike: an array of strike prices, also denoted as $K$.
                vol: volatility, also denoted as $\sigma_N$.
                t: time to maturity, also denoted as $T - t$ or $T$.


            Returns:
                TODO
            """
            d = (spot - strike) / (vol * jnp.sqrt(t))
            return jstats.norm.pdf(d) / (vol * jnp.sqrt(t))

        @staticmethod
        def speed(spot, strike, vol, t):
            # TODO double check that this is correct
            """Third derivative wrt spot (a.k.a. speed)."""
            d = (spot - strike) / (vol * jnp.sqrt(t))
            return - d * jstats.norm.pdf(d) / (vol**2 * t)


        @staticmethod
        def greeks(spot, strike, vol, t) -> tuple[Array, Array, Array]:
            r"""Greeks.

            As in 5.1 of https://arxiv.org/pdf/2104.08686.pdf.

            Args:
                spot: an array of spot prices, also denoted as $S_0$.
                strike: an array of strike prices, also denoted as $K$.
                vol: volatility, also denoted as $\sigma_N$.
                t: time to maturity, also denoted as $T - t$ or $T$.


            Returns:
                TODO
            """
            call = Bachelier.Call
            deltas = call.delta(spot, strike, vol, t)
            gammas = call.gamma(spot, strike, vol, t)
            speed = call.speed(spot, strike, vol, t)
            return deltas, gammas, speed
        

    






    def visualize_data(self, dataset: DifferentialData, name: str):

        fig_title_y = -0.12

        x = dataset.x
        y = dataset.y
        dy = dataset.dy
        ddy = dataset.ddy
        dddy = dataset.dddy

        baskets = jnp.dot(x, self.weights).reshape((-1, 1))

        
        # Create a single figure with 4 subplots
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Plot the first subplot
        axes[0].plot(baskets, y, '.', markersize=1, rasterized=True)
        axes[0].set_title(f"(a) Prices", y=fig_title_y, fontsize=15)
        axes[0].set_xlim(0, 2)

        # Plot the second subplot
        dydx_idx = 0
        axes[1].plot(baskets, dy[:, dydx_idx], '.', markersize=1, rasterized=True)
        axes[1].set_title(f"(b) Deltas", y=fig_title_y, fontsize=15)
        axes[1].set_xlim(0, 2)
    
        w = self.weights                      
        if dataset.order >= 2 and ddy is not None:
            ddy = jnp.einsum('bij,i,j->b', ddy, w, w) / ((w @ w) ** 2)  # (b,)
            # Calculate and plot gammas in the third subplot
            #pred_gammas = jnp.sum(pred_ddyddx, axis=(1, 2))
            axes[2].plot(baskets, ddy, '.', markersize=1, rasterized=True)
            axes[2].set_title(f"(c) Gammas", y=fig_title_y, fontsize=15)
            axes[2].set_xlim(0, 2)

        if dataset.order >= 3 and dddy is not None:
            # Calculate and plot speeds in the fourth subplot
            speeds = jnp.einsum('bijk,i,j,k->b', dataset.dddy, w, w, w) / ((w @ w) ** 3)  # (b,)
            #fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            axes[3].plot(baskets, speeds, '.', markersize=1, rasterized=True)
            axes[3].set_title(f"(d) Speeds", y=fig_title_y, fontsize=15)
            axes[3].set_xlim(0, 2)
        # Adjust the layout and save the figure to a PDF file
        plt.tight_layout()
        plt.show()
        return fig
        


    # visualize model predictions
    def plot_eval(self, pred_y, pred_dydx, pred_ddyddx, pred_dddydddx, test_ds: DifferentialData):

        title_y = -0.12

        baskets = jnp.dot(test_ds.x, self.weights).reshape((-1, 1))
        y_test = test_ds.y
        dydx_test = test_ds.dy
        gammas_test = test_ds.ddy      
        speeds_test = test_ds.dddy           
        

        #pred_y = pred_y[:, jnp.newaxis]

        # Create a single figure with 4 subplots
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Plot the first subplot
        axes[0].plot(baskets, pred_y, '.', markersize=1, rasterized=True)
        axes[0].plot(baskets, y_test, '.', markersize=1, rasterized=True)
        #axes[0].legend(['Pred Price', 'True Price'], loc='upper left')
        #axes[0].set_title(f"Prices \n rmse: {rmse(pred_y, y_test)}")
        axes[0].set_title(f"(a) Prices", y=title_y, fontsize=15)
        axes[0].set_xlim(0, 2)

        # Plot the second subplot
        dydx_idx = 0
        axes[1].plot(baskets, pred_dydx[:, dydx_idx], '.', markersize=1, rasterized=True)
        axes[1].plot(baskets, dydx_test[:, dydx_idx], '.', markersize=1, rasterized=True)
        #axes[1].legend(['Pred Delta', 'True Delta'], loc='upper left')
        #axes[1].set_title(f"Deltas\nrmse: {rmse(pred_dydx, dydx_test)}")
        axes[1].set_title(f"(b) Deltas", y=title_y, fontsize=15)
        axes[1].set_xlim(0, 2)

        # Calculate and plot gammas in the third subplot
        if gammas_test is not None:
            gammas_test_plot = jnp.sum(gammas_test, axis=(1, 2))
            pred_gammas_plot = jnp.sum(pred_ddyddx, axis=(1, 2))
            #w = self.weights   
            #gammas_test = jnp.einsum('bij,i,j->b', gammas_test, w, w) / ((w @ w) ** 2)  # (b,)
            #pred_gammas = jnp.einsum('bij,i,j->b', pred_ddyddx, w, w) / ((w @ w) ** 2)  # (b,)

            axes[2].plot(baskets, pred_gammas_plot, '.', markersize=1, label='Pred Gamma', rasterized=True)
            axes[2].plot(baskets, gammas_test_plot, '.', markersize=1, label='True Gamma', rasterized=True)
            #axes[2].legend()
            #axes[2].set_title(f"Gammas\nrmse: {rmse(pred_ddyddx, gammas_test)}")
            axes[2].set_title(f"(c) Gammas", y=title_y, fontsize=15)
            axes[2].set_xlim(0, 2)
        
        if speeds_test is not None:
            speeds_test_plot = jnp.sum(speeds_test, axis=(1, 2, 3))
            pred_speeds_plot = jnp.sum(pred_dddydddx, axis=(1, 2, 3))
            # Calculate and plot speeds in the fourth subplot
            #w = self.weights   
            #speeds_test = jnp.einsum('bijk,i,j,k->b', speeds_test, w, w, w) / ((w @ w) ** 3)  # (b,)
            #pred_speeds = jnp.einsum('bijk,i,j,k->b', pred_ddyddx, w, w, w) / ((w @ w) ** 3)  # (b,)

            axes[3].plot(baskets, pred_speeds_plot, '.', markersize=1, label='Pred Speed', rasterized=True)
            axes[3].plot(baskets, speeds_test_plot, '.', markersize=1, label='True Speed', rasterized=True)
            #axes[3].legend()
            #axes[3].set_title(f"Speeds\nrmse: {rmse(pred_dddydddx, speeds_test)}")
            axes[3].set_title(f"(d) Speeds", y=title_y, fontsize=15)
            axes[3].set_xlim(0, 2)

        # Adjust the layout and save the figure to a PDF file
        plt.tight_layout()
        # no legend
        plt.show()
        #now = datetime.datetime.now()
        #fig.savefig(f'result/eval_ml_{now}.pdf', bbox_inches='tight')
        return fig

