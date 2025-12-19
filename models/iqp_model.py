from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
import jax
import jax.numpy as jnp
import iqpopt as iqp
import iqpopt.gen_qml as gen
from iqpopt.gen_qml.utils import median_heuristic


@dataclass
class IQPConfig:
    n_qubits: int
    locality: int = 2              # support of local_gates
    n_ops: int = 1000              # number of Pauli-Z strings to sample for MMD
    n_samples: int = 1000          # Monte Carlo samples per operator
    stepsize: float = 0.01         # default training stepsize (if needed)
    use_sparse: bool = False       # pass sparse=True to IqpSimulator
    seed: Optional[int] = None     # PRNG seed
    sigmas: Optional[Union[float, List[float]]] = None
    init_strategy: str = "random" 
    init_scale: float = 1.0

class IQPModel:
    """
    Thin wrapper around iqpopt's IqpSimulator + gen_qml.mmd_loss_iqp
    providing a unified interface for the FLA modules.

    Interface:
        - loss(params) -> float
        - grad(params) -> ndarray
        - init_params_random(seed) -> ndarray
        - num_params (property)
    """

    def __init__(self, config: IQPConfig, dataset: np.ndarray):
        """
        Args:
            config: IQPConfig with model/training hyperparameters.
            dataset: numpy array of shape (N_samples, n_qubits) with {0,1} bits.
        """
        self.config = config
        self.dataset = np.asarray(dataset, dtype=np.int32)
        if self.dataset.shape[1] != config.n_qubits:
            raise ValueError(
                f"Dataset has {self.dataset.shape[1]} bits, "
                f"but config.n_qubits={config.n_qubits}"
            )

        # PRNG key
        if config.seed is None:
            config.seed = np.random.randint(0, 2**31 - 1)
        self._key = jax.random.PRNGKey(config.seed)

        self.gates = iqp.utils.local_gates(config.n_qubits, config.locality)
        self._n_params = len(self.gates)
        
        self.circuit = iqp.IqpSimulator(
            config.n_qubits, self.gates, sparse=config.use_sparse
        )

        # [수정] Kernel bandwidth sigmas 처리
        # None이면 median heuristic 계산, 단일 값이면 리스트로 변환
        if config.sigmas is None:
            base_sigma = float(median_heuristic(self.dataset))
            # 논문처럼 여러 스케일을 사용하고 싶다면 여기서 리스트로 확장 가능
            # 예: self.sigmas = [0.5 * base_sigma, base_sigma, 2.0 * base_sigma]
            # 여기서는 기본적으로 하나만 사용하도록 설정 (필요시 확장)
            self.sigmas = [base_sigma]
        elif isinstance(config.sigmas, (float, int)):
            self.sigmas = [float(config.sigmas)]
        else:
            self.sigmas = [float(s) for s in config.sigmas]

        # [수정] Pre-bind static arguments for the MMD loss
        # 여러 sigma에 대해 loss를 계산하고 평균을 냄
        def _loss_fn(params, key):
            total_loss = 0.0
            # JAX tracing 시 self.sigmas는 파이썬 리스트이므로 루프가 unrolling 됩니다.
            for s in self.sigmas:
                total_loss += gen.mmd_loss_iqp(
                    params=params,
                    iqp_circuit=self.circuit,
                    ground_truth=self.dataset,
                    sigma=s,  # 개별 sigma 적용
                    n_ops=config.n_ops,
                    n_samples=config.n_samples,
                    key=key,
                )
            return total_loss / len(self.sigmas)

        # self._loss_fn = _loss_fn
        # self._loss_grad_fn = jax.grad(lambda p, key: _loss_fn(p, key))
        # 1. Loss만 계산하는 함수 컴파일
        self._loss_fn_jit = jax.jit(_loss_fn)
        
        # 2. Gradient만 계산하는 함수 컴파일
        self._grad_fn_jit = jax.jit(jax.grad(lambda p, k: _loss_fn(p, k)))
        
        # 3. Loss와 Gradient를 동시에 계산하는 함수 컴파일 (속도 최적화)
        self._loss_and_grad_fn_jit = jax.jit(jax.value_and_grad(lambda p, k: _loss_fn(p, k)))

    # ------------------------------------------------------------------
    # Public interface used by FLA modules
    # ------------------------------------------------------------------

    @property
    def num_params(self) -> int:
        return self._n_params

    def init_params_random(self, seed: Optional[int] = None) -> np.ndarray:
        """
        config.init_strategy에 따라 초기화 수행.
        """
        if seed is None:
            seed = self.config.seed
        rng = np.random.default_rng(seed)

        # 1. Random Initialization (기존 방식)
        if self.config.init_strategy == "random":
            scale = 1.0 / np.sqrt(self.config.n_qubits)
            params = rng.normal(loc=0.0, scale=scale, size=(self._n_params,))
            return params.astype(np.float32)

        # 2. Data-dependent Initialization (논문 방식)
        elif self.config.init_strategy == "data_dependent":
            params = np.zeros(self._n_params, dtype=np.float32)
            
            # (1) 데이터 통계 계산
            # 평균 (0, 1 데이터 그대로 사용)
            means = np.mean(self.dataset, axis=0) 
            
            # 공분산 (논문: -1, 1로 변환 후 계산)
            dataset_spin = 2 * self.dataset - 1
            # rowvar=False: 각 컬럼이 변수(qubit)임
            cov_matrix = np.cov(dataset_spin, rowvar=False) 

            # (2) 게이트별 파라미터 할당
            for i, gate in enumerate(self.gates):
                qubits = gate[0] # gate is tuple like ((q1, q2, ...), 'name')
                
                # Single-qubit gate
                if len(qubits) == 1:
                    q = qubits[0]
                    # 논문 Section 8.1.2: arcsin(sqrt(<x_j>))
                    # 값이 0~1 범위를 벗어나지 않도록 클리핑
                    m = np.clip(means[q], 0.0, 1.0)
                    params[i] = np.arcsin(np.sqrt(m))
                
                # Two-qubit gate
                elif len(qubits) == 2:
                    q1, q2 = qubits
                    # 논문: initialized proportional to covariance
                    cov_val = cov_matrix[q1, q2]
                    params[i] = cov_val * self.config.init_scale
                
                # 그 외 (High-order gates)
                else:
                    # 논문: independent zero-mean normal
                    params[i] = rng.normal(loc=0.0, scale=0.01) # 작은 노이즈
            # 노이즈 크기 설정 (config.init_scale을 재사용하거나 0.1 정도 사용)
            noise_scale = self.config.init_scale if self.config.init_scale else 0.1
            
            noise = rng.uniform(
                low=-noise_scale, 
                high=noise_scale, 
                size=self._n_params
            )
            
            # 최종 파라미터 = 데이터 기반 위치 + 랜덤 노이즈
            params = params + noise
            
            return params.astype(np.float32)

        else:
            raise ValueError(f"Unknown init_strategy: {self.config.init_strategy}")

    def loss(self, params: np.ndarray) -> float:
        """
        Compute MMD^2 loss for given parameters.
        """
        params = jnp.asarray(params)
        # Option: split key for each call to avoid reuse
        self._key, subkey = jax.random.split(self._key)
        loss_val = self._loss_fn_jit(params, subkey)
        return float(loss_val)

    def grad(self, params: np.ndarray) -> np.ndarray:
        """
        Compute gradient of the loss w.r.t. parameters.
        """
        params = jnp.asarray(params)
        self._key, subkey = jax.random.split(self._key)
        grad_val = self._grad_fn_jit(params, subkey)
        return np.asarray(grad_val, dtype=np.float32)

    # Optional: combined loss/grad for efficiency
    def loss_and_grad(self, params: np.ndarray) -> tuple[float, np.ndarray]:
        params = jnp.asarray(params)
        self._key, subkey = jax.random.split(self._key)

        l, g = self._loss_and_grad_fn_jit(params, subkey)
        return float(l), np.asarray(g, dtype=np.float32)

    def get_jax_functions(self):
        """
        Returns:
            (loss_fn, grad_fn, value_and_grad_fn)
            These are JIT-compiled functions that take (params, key).
        """
        # __init__에서 생성한 jit 함수들을 반환
        # _loss_fn_jit 등이 __init__에 정의되어 있어야 함 (이전 단계에서 적용했음)
        return self._loss_fn_jit, self._grad_fn_jit, self._loss_and_grad_fn_jit

    # qlandscape/models/iqp_model.py

    def get_dynamic_jax_functions(self):
        """
        Sigma를 고정하지 않고, 입력 인자(JAX Array)로 받는 JIT 함수를 반환합니다.
        Returns:
            dynamic_loss_and_grad_fn(params, sigmas_array, key) -> (loss, grad)
        """
        
        def _dynamic_loss(params, sigmas_array, key):
            # vmap을 사용하여 여러 sigma에 대한 loss를 동시에 계산하고 평균냄
            def single_sigma_loss(s):
                # [수정 핵심] iqpopt 라이브러리의 mmd_loss_iqp는 내부적으로 
                # 'for sigma in sigmas:'를 수행하므로 입력이 반복 가능(Iterable)해야 합니다.
                # vmap은 스칼라(0-d)를 넘겨주므로, 이를 1차원 배열([s])로 감싸서 전달합니다.
                s_iterable = jnp.expand_dims(s, 0)
                
                return gen.mmd_loss_iqp(
                    params=params,
                    iqp_circuit=self.circuit,
                    ground_truth=self.dataset,
                    sigma=s_iterable,  # 0-d Scalar -> 1-d Array 변환 전달
                    n_ops=self.config.n_ops,
                    n_samples=self.config.n_samples,
                    key=key,
                )
            
            # sigmas_array의 모든 원소에 대해 병렬 계산
            losses = jax.vmap(single_sigma_loss)(sigmas_array)
            return jnp.mean(losses)

        # (params, sigmas, key) -> (loss, grads)
        return jax.jit(jax.value_and_grad(_dynamic_loss, argnums=0))
    # Optional hook for FLA: convert numpy to JAX / vice versa if needed
    def to_jax(self, params: np.ndarray) -> "jnp.ndarray":
        return jnp.asarray(params)

    def to_numpy(self, params: "jnp.ndarray") -> np.ndarray:
        return np.asarray(params, dtype=np.float32)
