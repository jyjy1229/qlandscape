from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union, List

import numpy as np

import jax
import jax.numpy as jnp

import importlib
import types
import sys
import os


@dataclass
class FBMConfig:
    N: int
    n_layers: int = 5
    learning_rate: float = 1e-3
    no_of_Z_samples: int = 1000
    length_cutoff: int = 2
    sigmas: Optional[Union[float, List[float]]] = None
    seed: Optional[int] = None
    src_module: str = "src"
    lib_path: Optional[str] = None


class FBMModel:
    """
    Wrapper around the fbm-classical-training 'src' package.
    """

    def __init__(self, config: FBMConfig, training_set: np.ndarray):
        self.config = config
        self.training_set = np.asarray(training_set, dtype=np.int32)

        if config.lib_path is not None:
            abs_path = os.path.abspath(config.lib_path)
            if abs_path not in sys.path:
                print(f"[FBMModel] Adding '{abs_path}' to sys.path...")
                sys.path.append(abs_path)

        try:
            fbm_src: types.ModuleType = importlib.import_module(config.src_module)
        except ImportError as e:
            path_hint = f" (Current lib_path: {config.lib_path})" if config.lib_path else ""
            raise ImportError(
                f"Could not import module '{config.src_module}'{path_hint}.\n"
                "Please check 'lib_path' in your config yaml.\n"
                "It should point to the folder CONTAINING the 'src' directory."
            ) from e

        try:
            self._median_heuristic = getattr(fbm_src, "median_heuristic")
            self._get_loss_and_grad_estimator = getattr(
                fbm_src, "get_loss_and_grad_estimator"
            )
            self._set_seed = getattr(fbm_src, "set_seed")
        except AttributeError as e:
            raise ImportError(
                f"Could not find expected functions in {config.src_module}.\n"
                "Expected: median_heuristic, get_loss_and_grad_estimator, set_seed.\n"
                "Check fbm-classical-training/src/__init__.py or adjust fbm_model.py."
            ) from e

        if config.seed is None:
            config.seed = np.random.randint(0, 2**31 - 1)
        self._set_seed(config.seed)

        if config.sigmas is None:
            heuristic_sigma = float(np.sqrt(self._median_heuristic(self.training_set)))
            self.sigmas = [heuristic_sigma, 2.0 * heuristic_sigma]
        elif isinstance(config.sigmas, (float, int)):
            self.sigmas = [float(config.sigmas)]
        else:
            self.sigmas = [float(s) for s in config.sigmas]

        self.N = config.N
        self.n_layers = config.n_layers
        self.no_of_Z_samples = config.no_of_Z_samples
        self.length_cutoff = config.length_cutoff

        n_bits = 4 * self.N
        d = 2 * n_bits
        no_of_weights_per_layer = d * (d - 1) // 2
        self._n_params = self.N + self.n_layers * no_of_weights_per_layer

        # Estimator 함수 생성
        self._estimate_loss_and_grad = self._get_loss_and_grad_estimator(
            sigmas=self.sigmas,
            no_of_Z_samples=self.no_of_Z_samples,
            N=self.N,
            training_set=self.training_set,
            length_cutoff=self.length_cutoff,
        )

        gpu_devices = jax.devices("gpu")
        self._device = gpu_devices[0] if gpu_devices else jax.devices()[0]
        print(f"[FBMModel] Using JAX device: {self._device}")

        # [중요] 이제 라이브러리가 고쳐졌으므로 JIT을 켭니다!
        # 이렇게 하면 Random Walk와 2D Slice 속도가 비약적으로 빨라집니다.
        self._estimate_loss_and_grad_jit = jax.jit(self._estimate_loss_and_grad)

    @property
    def num_params(self) -> int:
        return self._n_params

    def _to_device_array(self, params: np.ndarray) -> jnp.ndarray:
        arr = jnp.asarray(params, dtype=jnp.float32)
        return jax.device_put(arr, self._device)

    def init_params_random(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is None:
            seed = self.config.seed
        rng = np.random.default_rng(seed)

        alphas = rng.random(size=(self.N,), dtype=np.float32) * 2 * np.pi
        
        d = 8 * self.N
        no_of_weights_per_layer = d * (d - 1) // 2
        no_of_weights = self.n_layers * no_of_weights_per_layer
        thetas = rng.random(size=(no_of_weights,), dtype=np.float32) * 2 * np.pi

        weights = np.concatenate([alphas, thetas], axis=0)
        assert weights.shape[0] == self._n_params
        return weights.astype(np.float32)

    def loss(self, params: np.ndarray) -> float:
        params_jax = self._to_device_array(params)
        # JIT 된 함수 호출
        loss_val, _ = self._estimate_loss_and_grad_jit(params_jax)
        return float(loss_val)

    def grad(self, params: np.ndarray) -> np.ndarray:
        params_jax = self._to_device_array(params)
        _, grad_val = self._estimate_loss_and_grad_jit(params_jax)
        return np.asarray(grad_val, dtype=np.float32)

    def loss_and_grad(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        params_jax = self._to_device_array(params)
        loss_val, grad_val = self._estimate_loss_and_grad_jit(params_jax)
        return float(loss_val), np.asarray(grad_val, dtype=np.float32)