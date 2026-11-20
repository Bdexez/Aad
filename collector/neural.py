"""Reconstruction des mesures AAD avec un goulot tanh ou linéaire."""

from __future__ import annotations

from collections.abc import Sequence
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


def _standardize(values, center, scale):
    np = _numpy()
    with np.errstate(over="ignore"):
        centered = values - center
    scaled = centered / scale
    # Si la soustraction déborde, diviser d'abord peut conserver un résultat fini.
    overflow = np.isinf(centered)
    if overflow.any():
        rows, columns = np.nonzero(overflow)
        scaled[rows, columns] = values[rows, columns] / scale[columns] - center[columns] / scale[columns]
    return scaled


@dataclass(frozen=True)
class Autoencoder:
    center: NDArray[np.float64]
    scale: NDArray[np.float64]
    encoder: NDArray[np.float64]
    hidden_bias: NDArray[np.float64]
    decoder: NDArray[np.float64]
    output_bias: NDArray[np.float64]
    activation: str = "tanh"
    decoder_bias: NDArray[np.float64] | None = None
    output_weights: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError("activation de l'autoencodeur inconnue")
        if (self.decoder_bias is None) != (self.output_weights is None):
            raise ValueError("paramètres incomplets pour le décodeur non linéaire")
        if self.output_weights is not None and self.activation != "tanh":
            raise ValueError("le décodeur non linéaire nécessite l'activation tanh")

    @property
    def decoder_width(self) -> int | None:
        return None if self.decoder_bias is None else len(self.decoder_bias)

    def residuals(self, values: ArrayLike, *, strict: bool = True) -> NDArray[np.float64]:
        """Retourne les erreurs de reconstruction en unités standardisées."""
        np = _numpy()
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.center) or not np.isfinite(values).all():
            raise ValueError("l'autoencodeur attend des mesures complètes et de largeur fixe")
        behavior = "raise" if strict else "ignore"
        with np.errstate(over=behavior, invalid=behavior, divide=behavior):
            scaled = _standardize(values, self.center, self.scale)
            hidden = scaled @ self.encoder + self.hidden_bias
            if self.activation == "tanh":
                hidden = np.tanh(hidden)
            decoded = hidden @ self.decoder
            if self.output_weights is not None:
                decoded = np.tanh(decoded + self.decoder_bias) @ self.output_weights
            return scaled - (decoded + self.output_bias)


def fit_autoencoder(
    values: ArrayLike,
    *,
    hidden_size: int,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = 0,
    learning_rate: float = 0.01,
    activation: str = "tanh",
    decoder_width: int | None = None,
    metric_names: Sequence[str] | None = None,
) -> Autoencoder:
    """Standardise les mesures d'entraînement et minimise leur erreur quadratique."""
    np = _numpy()
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("l'entraînement nécessite au moins deux mesures complètes")
    width = values.shape[1]
    if metric_names is not None and len(metric_names) != width:
        raise ValueError("le nombre de noms de métriques doit correspondre aux colonnes d'entraînement")
    if not 1 <= hidden_size < width:
        raise ValueError("--hidden-size doit être compris entre 1 et le nombre de métriques moins 1")
    if activation not in ACTIVATIONS:
        raise ValueError("activation de l'autoencodeur inconnue")
    if decoder_width is not None and (activation != "tanh" or decoder_width < 1):
        raise ValueError("--decoder-width nécessite une largeur positive et l'activation tanh")
    if activation == "linear" and hidden_size >= len(values):
        raise ValueError("la dimension du goulot linéaire doit être inférieure au nombre de mesures")
    if epochs < 1 or seed < 0 or learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError("époques, graine ou taux d'apprentissage invalide")

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        minima = values.min(axis=0)
        maxima = values.max(axis=0)
        constant = np.flatnonzero(minima == maxima)
        if constant.size:
            details = ""
            if metric_names is not None:
                names = ", ".join(metric_names[index] for index in constant)
                details = f" ({names})"
            raise ValueError(f"retirez les métriques constantes des colonnes d'entraînement{details}")
        # Un facteur puissance de deux préserve les mantisses tout en bornant les carrés.
        _, exponents = np.frexp(np.maximum(-minima, maxima))
        bounded = np.ldexp(values, -exponents)
        bounded_min = np.ldexp(minima, -exponents)
        bounded_max = np.ldexp(maxima, -exponents)
        mean = np.clip(bounded.mean(axis=0), bounded_min, bounded_max)
        center = np.ldexp(mean, exponents)
        spread = np.minimum(bounded.std(axis=0), np.maximum(-bounded_min, bounded_max))
        scale = np.ldexp(spread, exponents)
        if (scale == 0).any():
            raise ValueError("la dispersion de certaines métriques est trop petite pour être représentée")
        scaled = _standardize(values, center, scale)
        if activation == "linear":
            _, _, axes = np.linalg.svd(scaled, full_matrices=False)
            decoder = axes[:hidden_size].copy()
            return Autoencoder(center, scale, decoder.T, np.zeros(hidden_size), decoder, np.zeros(width), activation)

        rng = np.random.default_rng(seed)
        sizes = [width, hidden_size]
        if decoder_width is not None:
            sizes.append(decoder_width)
        sizes.append(width)
        layers = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            limit = math.sqrt(6 / (fan_in + fan_out))
            layers.append((rng.uniform(-limit, limit, (fan_in, fan_out)), np.zeros(fan_out)))
        means = [tuple(np.zeros_like(param) for param in layer) for layer in layers]
        variances = [tuple(np.zeros_like(param) for param in layer) for layer in layers]
        beta1, beta2 = 0.9, 0.999
        step = 0
        batch_size = 128
        for _ in range(epochs):
            indices = rng.permutation(len(scaled))
            for start in range(0, len(indices), batch_size):
                batch = scaled[indices[start:start + batch_size]]
                activations = [batch]
                for weights, biases in layers[:-1]:
                    activations.append(np.tanh(activations[-1] @ weights + biases))
                weights, biases = layers[-1]
                gradient = (2 / batch.size) * (activations[-1] @ weights + biases - batch)

                # Adam avec correction du biais des moments aux premiers pas.
                step += 1
                first_correction = 1 - beta1 ** step
                second_correction = 1 - beta2 ** step
                for index in range(len(layers) - 1, -1, -1):
                    inputs = activations[index]
                    grads = (inputs.T @ gradient, gradient.sum(axis=0))
                    if index:
                        gradient = (gradient @ layers[index][0].T) * (1 - inputs * inputs)
                    for param, mean, variance, grad in zip(layers[index], means[index], variances[index], grads):
                        mean *= beta1
                        mean += (1 - beta1) * grad
                        variance *= beta2
                        variance += (1 - beta2) * grad * grad
                        param -= learning_rate * (mean / first_correction) / (np.sqrt(variance / second_correction) + 1e-8)

    encoder, hidden_bias = layers[0]
    decoder, second_bias = layers[1]
    final_weights, output_bias = layers[-1]
    return Autoencoder(
        center, scale, encoder, hidden_bias, decoder, output_bias,
        decoder_bias=second_bias if decoder_width is not None else None,
        output_weights=final_weights if decoder_width is not None else None,
    )
