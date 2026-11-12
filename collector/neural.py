"""Reconstruction des mesures AAD avec un goulot tanh ou linéaire."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray


ACTIVATIONS = ("tanh", "linear")
DEFAULT_EPOCHS = 80


def _numpy():
    try:
        import numpy
    except ImportError as exc:
        raise ValueError("l'autoencodeur nécessite NumPy (pip install '.[ml]' depuis le dépôt AAD)") from exc
    return numpy


@dataclass(frozen=True)
class Autoencoder:
    center: NDArray[np.float64]
    scale: NDArray[np.float64]
    encoder: NDArray[np.float64]
    hidden_bias: NDArray[np.float64]
    decoder: NDArray[np.float64]
    output_bias: NDArray[np.float64]
    activation: str = "tanh"

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError("activation de l'autoencodeur inconnue")

    def residuals(self, values: ArrayLike) -> NDArray[np.float64]:
        """Retourne les erreurs de reconstruction en unités standardisées."""
        np = _numpy()
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.center) or not np.isfinite(values).all():
            raise ValueError("l'autoencodeur attend des mesures complètes et de largeur fixe")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scaled = (values - self.center) / self.scale
            hidden = scaled @ self.encoder + self.hidden_bias
            if self.activation == "tanh":
                hidden = np.tanh(hidden)
            return scaled - (hidden @ self.decoder + self.output_bias)


def fit_autoencoder(
    values: ArrayLike,
    *,
    hidden_size: int,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = 0,
    learning_rate: float = 0.01,
    activation: str = "tanh",
) -> Autoencoder:
    """Standardise les mesures d'entraînement et minimise leur erreur quadratique."""
    np = _numpy()
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("l'entraînement nécessite au moins deux mesures complètes")
    width = values.shape[1]
    if not 1 <= hidden_size < width:
        raise ValueError("--hidden-size doit être compris entre 1 et le nombre de métriques moins 1")
    if activation not in ACTIVATIONS:
        raise ValueError("activation de l'autoencodeur inconnue")
    if activation == "linear" and hidden_size >= len(values):
        raise ValueError("la dimension du goulot linéaire doit être inférieure au nombre de mesures")
    if epochs < 1 or seed < 0 or learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("époques, graine ou taux d'apprentissage invalide")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if (values.min(axis=0) == values.max(axis=0)).any():
            raise ValueError("retirez les métriques constantes des colonnes d'entraînement")
        center = values.mean(axis=0)
        scale = values.std(axis=0)
        if (scale == 0).any():
            raise ValueError("la dispersion de certaines métriques est trop petite pour être représentée")
        scaled = (values - center) / scale
        hidden_bias = np.zeros(hidden_size)
        output_bias = np.zeros(width)
        if activation == "linear":
            _, _, axes = np.linalg.svd(scaled, full_matrices=False)
            decoder = axes[:hidden_size].copy()
            return Autoencoder(center, scale, decoder.T, hidden_bias, decoder, output_bias, activation)

        rng = np.random.default_rng(seed)
        limit = math.sqrt(6 / (width + hidden_size))
        encoder = rng.uniform(-limit, limit, (width, hidden_size))
        decoder = rng.uniform(-limit, limit, (hidden_size, width))
        params = (encoder, hidden_bias, decoder, output_bias)
        means = [np.zeros_like(param) for param in params]
        variances = [np.zeros_like(param) for param in params]
        beta1, beta2 = 0.9, 0.999
        step = 0
        batch_size = 128
        for _ in range(epochs):
            indices = rng.permutation(len(scaled))
            for start in range(0, len(indices), batch_size):
                batch = scaled[indices[start:start + batch_size]]
                hidden = np.tanh(batch @ encoder + hidden_bias)
                output_gradient = (2 / batch.size) * (hidden @ decoder + output_bias - batch)
                hidden_gradient = (output_gradient @ decoder.T) * (1 - hidden * hidden)
                gradients = (
                    batch.T @ hidden_gradient, hidden_gradient.sum(axis=0),
                    hidden.T @ output_gradient, output_gradient.sum(axis=0),
                )
                # Adam avec correction du biais des moments aux premiers pas.
                step += 1
                for param, mean, variance, grad in zip(params, means, variances, gradients):
                    mean *= beta1
                    mean += (1 - beta1) * grad
                    variance *= beta2
                    variance += (1 - beta2) * grad * grad
                    param -= learning_rate * (mean / (1 - beta1 ** step)) / (
                        np.sqrt(variance / (1 - beta2 ** step)) + 1e-8
                    )

    return Autoencoder(center, scale, encoder, hidden_bias, decoder, output_bias)
