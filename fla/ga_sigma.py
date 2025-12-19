# qlandscape/fla/ga_sigma.py

from __future__ import annotations

import sys
from pathlib import Path
_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from dataclasses import dataclass
from typing import List, Dict, Any, Literal, Optional, Union
import copy
import numpy as np
import yaml
import jax
import jax.numpy as jnp
from iqpopt.gen_qml.utils import median_heuristic, sigma_heuristic

# JAX Warning 억제
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="pennylane")

from qlandscape.models.iqp_model import IQPConfig, IQPModel
from qlandscape.models.fbm_model import FBMConfig, FBMModel

# -----------------------------
# GA 설정
# -----------------------------

@dataclass
class GASigmaConfig:
    pop_size: int = 16
    n_generations: int = 20
    inner_steps: int = 50
    min_len: int = 2
    max_len: int = 4
    sigma_log_std: float = 0.3
    add_prob: float = 0.2
    del_prob: float = 0.1
    crossover_rate: float = 0.95
    tournament_k: int = 3
    seed: int = 1234

@dataclass
class Individual:
    log_sigmas: np.ndarray
    fitness: float = np.inf

    @property
    def sigmas(self) -> np.ndarray:
        return np.exp(self.log_sigmas)

    def clone(self) -> "Individual":
        return Individual(self.log_sigmas.copy(), float(self.fitness))

# -----------------------------
# Config / Dataset 로딩
# -----------------------------
def load_experiment_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def load_dataset_from_cfg(cfg: Dict[str, Any]) -> np.ndarray:
    dcfg = cfg["dataset"]
    data_path = Path(dcfg["path"])
    if str(data_path).endswith('.csv'):
        delimiter = ','
    else:
        delimiter = None
    try:
        data = np.loadtxt(data_path, delimiter=delimiter).astype(np.int32)
    except ValueError:
        data = np.loadtxt(data_path, delimiter=',').astype(np.int32)
    return data

def build_iqp_config(iqp_cfg: Dict[str, Any]) -> IQPConfig:
    return IQPConfig(
        n_qubits=iqp_cfg["n_qubits"],
        locality=iqp_cfg.get("locality", 2),
        n_ops=iqp_cfg.get("n_ops", 1000),
        n_samples=iqp_cfg.get("n_samples", 1000),
        stepsize=iqp_cfg.get("stepsize", 0.01),
        use_sparse=iqp_cfg.get("use_sparse", False),
        seed=iqp_cfg.get("seed"),
        sigmas=None, # Dummy
        init_strategy=iqp_cfg.get("init_strategy", "random"),
        init_scale=iqp_cfg.get("init_scale", 1.0),
    )

def build_fbm_config(fbm_cfg: Dict[str, Any]) -> FBMConfig:
    return FBMConfig(
        N=fbm_cfg["N"],
        n_layers=fbm_cfg.get("n_layers", 5),
        learning_rate=fbm_cfg.get("learning_rate", 1e-3),
        no_of_Z_samples=fbm_cfg.get("no_of_Z_samples", 1000),
        length_cutoff=fbm_cfg.get("length_cutoff", 2),
        sigmas=None, # Dummy
        seed=fbm_cfg.get("seed"),
        src_module=fbm_cfg.get("src_module", "src"),
        lib_path=fbm_cfg.get("lib_path"),
    )

# -----------------------------
# GA helper
# -----------------------------

def init_population(base_sigmas: List[float], ga_cfg: GASigmaConfig, rng: np.random.Generator) -> List[Individual]:
    log_centers = np.log(np.array(base_sigmas))
    pop: List[Individual] = []
    for _ in range(ga_cfg.pop_size):
        L = len(log_centers)
        current_centers = log_centers
        if L < ga_cfg.min_len:
             diff = ga_cfg.min_len - L
             current_centers = np.pad(current_centers, (0, diff), 'edge')
        log_sig = current_centers + ga_cfg.sigma_log_std * rng.normal(size=current_centers.shape)
        pop.append(Individual(log_sig.astype(np.float32)))
    return pop

def tournament_select(pop: List[Individual], rng: np.random.Generator, k: int) -> Individual:
    idxs = rng.integers(0, len(pop), size=k)
    best = pop[idxs[0]]
    for idx in idxs[1:]:
        cand = pop[idx]
        if cand.fitness < best.fitness:
            best = cand
    return best

def crossover(p1: Individual, p2: Individual, ga_cfg: GASigmaConfig, rng: np.random.Generator) -> Individual:
    if rng.random() > ga_cfg.crossover_rate:
        return p1.clone() if p1.fitness <= p2.fitness else p2.clone()
    L1 = len(p1.log_sigmas)
    L2 = len(p2.log_sigmas)
    minL = max(ga_cfg.min_len, min(L1, L2))
    maxL = min(ga_cfg.max_len, max(L1, L2))
    if minL == maxL: Lc = minL
    else: Lc = rng.integers(minL, maxL + 1)
    log_child = np.zeros(Lc, dtype=np.float32)
    for i in range(Lc):
        vals = []
        if i < L1: vals.append(p1.log_sigmas[i])
        if i < L2: vals.append(p2.log_sigmas[i])
        if len(vals) == 2:
            alpha = rng.random()
            log_child[i] = alpha * vals[0] + (1.0 - alpha) * vals[1]
        else:
            log_child[i] = vals[0]
    return Individual(log_child)

def mutate(ind: Individual, ga_cfg: GASigmaConfig, rng: np.random.Generator) -> Individual:
    log_sig = ind.log_sigmas.copy()
    log_sig = log_sig + ga_cfg.sigma_log_std * rng.normal(size=log_sig.shape)
    if len(log_sig) < ga_cfg.max_len and rng.random() < ga_cfg.add_prob:
        mu = float(log_sig.mean())
        new_val = mu + ga_cfg.sigma_log_std * rng.normal()
        log_sig = np.concatenate([log_sig, np.array([new_val], dtype=log_sig.dtype)])
    if len(log_sig) > ga_cfg.min_len and rng.random() < ga_cfg.del_prob:
        idx = rng.integers(0, len(log_sig))
        log_sig = np.delete(log_sig, idx)
    return Individual(log_sig.astype(np.float32))

# -----------------------------
# [핵심] 재컴파일 없는 고속 평가
# -----------------------------

# qlandscape/fla/ga_sigma.py 내부

def evaluate_individual_no_recompile(
    ind: Individual,
    val_sigmas: List[float],
    model_instance: Union[IQPModel, FBMModel],
    dynamic_loss_and_grad_fn,
    inner_steps: int,
    seed: int,
    step_size: float
) -> float:
    
    # --- [1. 학습 (Training)] ---
    
    # 1. 학습용 Sigma (JAX Array)
    current_sigmas_jax = jnp.array(ind.sigmas, dtype=jnp.float32)
    
    # 2. 초기 파라미터 & 키
    params = model_instance.init_params_random(seed=seed)
    params_jax = jnp.asarray(params)
    key = jax.random.PRNGKey(seed)
    # 키를 쪼개서 학습용(train_keys)과 검증용(val_key)으로 나눔
    key_train, key_val = jax.random.split(key)
    scan_keys = jax.random.split(key_train, inner_steps)
    
    # 3. 학습 루프 (Scan)
    def train_step(carry, key_t):
        curr_params = carry
        _, grads = dynamic_loss_and_grad_fn(curr_params, current_sigmas_jax, key_t)
        new_params = curr_params - step_size * grads
        return new_params, None

    # GPU 고속 학습 실행
    # (여기서 Sigma 개수(2~4)에 따라 최대 3번만 컴파일됨)
    final_params, _ = jax.lax.scan(train_step, params_jax, scan_keys)
    
    # --- [2. 검증 (Validation) - 여기가 빨라짐!] ---
    
    # 4. 검증용 Sigma도 JAX Array로 변환
    val_sigmas_jax = jnp.array(val_sigmas, dtype=jnp.float32)
    
    # 5. 모델 생성 없이 Dynamic 함수로 즉시 계산
    # dynamic_loss_and_grad_fn은 내부적으로 vmap을 써서 평균 Loss를 리턴함.
    # 우리가 원하는 게 바로 (모든 val_sigma에 대한 평균 Loss)이므로 그대로 쓰면 됨.
    # (여기서 Sigma 개수(5)에 대해 딱 1번만 컴파일됨)
    
    val_loss, _ = dynamic_loss_and_grad_fn(final_params, val_sigmas_jax, key_val)
    
    return float(val_loss)


# -----------------------------
# GA 메인 루프
# -----------------------------

def run_ga_for_model(
    model_type: Literal["iqp", "fbm"],
    cfg: Dict[str, Any],
    dataset: np.ndarray,
    ga_cfg: GASigmaConfig,
) -> Individual:
    rng = np.random.default_rng(ga_cfg.seed)

    # h_val 계산
    h_val = float(sigma_heuristic(dataset[:1000])[0])
    print(f"[GA] Dataset natural scale (h) = {h_val:.4f}")

    # Validation Sigmas
    validation_sigmas = [
        0.25 * h_val, 0.50 * h_val, 1.00 * h_val, 2.00 * h_val, 4.00 * h_val
    ]
    print(f"[GA] Validation Spectrum: {[round(s, 4) for s in validation_sigmas]}")

    # Initialization
    base_sigmas = [0.5 * h_val, 1.0 * h_val]
    print(f"[GA] Initialization Sigmas: {[round(s, 4) for s in base_sigmas]}")

    # [중요] 모델 인스턴스를 루프 밖에서 *단 한 번* 생성
    if model_type == "iqp":
        base_model_cfg = build_iqp_config(cfg["iqp"])
        # Dummy sigma로 초기화 (어차피 Dynamic 함수 쓸 거임)
        base_model_cfg.sigmas = [1.0] 
        model_instance = IQPModel(base_model_cfg, dataset)
        step_size = base_model_cfg.stepsize
    else:
        # FBM은 Dynamic Sigma 구현이 까다로울 수 있음 (src_module 의존)
        # 만약 FBM을 돌리신다면 FBMModel에도 get_dynamic_jax_functions 구현 필요
        base_model_cfg = build_fbm_config(cfg["fbm"])
        base_model_cfg.sigmas = [1.0]
        model_instance = FBMModel(base_model_cfg, dataset)
        step_size = base_model_cfg.learning_rate

    # [중요] Dynamic Sigma 함수 추출 (딱 한 번)
    try:
        dynamic_loss_and_grad_fn = model_instance.get_dynamic_jax_functions()
    except AttributeError:
        print("Error: IQPModel/FBMModel에 'get_dynamic_jax_functions'가 없습니다.")
        print("iqp_model.py에 해당 메서드를 추가했는지 확인해주세요.")
        sys.exit(1)

    pop = init_population(base_sigmas, ga_cfg, rng)
    best: Optional[Individual] = None

    for gen in range(ga_cfg.n_generations):
        fitness_values = []
        for i, ind in enumerate(pop):
            if np.isfinite(ind.fitness):
                fitness_values.append(ind.fitness)
                continue
            
            indiv_seed = ga_cfg.seed + 1000 * gen + i
            try:
                # [수정] 모델을 새로 만들지 않고 기존 인스턴스와 Dynamic 함수 재사용
                f_val = evaluate_individual_no_recompile(
                    ind, validation_sigmas, 
                    model_instance,             # 인스턴스 재사용
                    dynamic_loss_and_grad_fn,   # JIT 함수 재사용
                    ga_cfg.inner_steps, 
                    indiv_seed,
                    step_size
                )
                ind.fitness = f_val
            except Exception as e:
                print(f"[Warning] Eval failed: {e}")
                import traceback
                traceback.print_exc()
                ind.fitness = 1e9
            
            fitness_values.append(ind.fitness)

        pop.sort(key=lambda x: x.fitness)
        gen_best = pop[0]
        gen_mean = float(np.mean([ind.fitness for ind in pop]))

        if best is None or gen_best.fitness < best.fitness:
            best = gen_best.clone()

        print(
            f"[GA][{model_type}] Gen {gen:03d} | "
            f"best={gen_best.fitness:.6f}, mean={gen_mean:.6f} | "
            f"sigmas={[round(s, 3) for s in gen_best.sigmas]}"
        )

        # Evolution ...
        new_pop: List[Individual] = []
        new_pop.append(pop[0].clone())
        if ga_cfg.pop_size > 1: new_pop.append(pop[1].clone())

        while len(new_pop) < ga_cfg.pop_size:
            p1 = tournament_select(pop, rng, ga_cfg.tournament_k)
            p2 = tournament_select(pop, rng, ga_cfg.tournament_k)
            child = crossover(p1, p2, ga_cfg, rng)
            child = mutate(child, ga_cfg, rng)
            child.fitness = np.inf
            new_pop.append(child)
        pop = new_pop

    assert best is not None
    print("\n=== GA finished ===")
    print(f"[GA] Best sigmas = {best.sigmas.tolist()}")
    print(f"[GA] Best Loss   = {best.fitness:.6f}")
    return best

# CLI (생략 - 위와 동일)
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["iqp", "fbm"], required=True)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--pop-size", type=int, default=16)
    parser.add_argument("--inner-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    exp_cfg = load_experiment_config(args.config)
    dataset = load_dataset_from_cfg(exp_cfg)
    ga_cfg = GASigmaConfig(
        pop_size=args.pop_size, n_generations=args.generations,
        inner_steps=args.inner_steps, seed=args.seed
    )
    best = run_ga_for_model(args.model, exp_cfg, dataset, ga_cfg)
    print(f"\nRecommended Config:\n{args.model}:\n  sigmas: {best.sigmas.tolist()}")

if __name__ == "__main__":
    main()