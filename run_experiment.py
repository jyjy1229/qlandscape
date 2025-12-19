# qlandscape/run_experiment.py

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Literal, Dict, Any

# Add parent directory to path so 'qlandscape' package can be found
_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

# Set matplotlib backend before importing pyplot (for headless servers)
import matplotlib
matplotlib.use('Agg')

import numpy as np
import yaml
import matplotlib.pyplot as plt

from qlandscape.models.iqp_model import IQPModel, IQPConfig
from qlandscape.models.fbm_model import FBMModel, FBMConfig
from qlandscape.fla.random_walk import random_walk
from qlandscape.fla.gradient_stats import sample_gradient_stats
from qlandscape.fla.local_minima import multi_start_minima
from qlandscape.fla.line_plots import line_interpolation_loss
from qlandscape.utils.logging import setup_logger
from qlandscape.utils.plotting import (
    plot_random_walk,
    plot_gradient_norm_hist,
    plot_line_slice,
    plot_plane_slice,
)
from qlandscape.utils.seed import set_global_seed


ModelChoice = Literal["iqp", "fbm", "both"]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_dataset(path: str) -> np.ndarray:
    print(f"Loading dataset from: {path}")
    
    # 파일 확장자에 따라 구분자(delimiter) 자동 설정
    if path.endswith('.csv'):
        delimiter = ','
    else:
        delimiter = None  # None이면 공백(스페이스) 기준
        
    try:
        data = np.loadtxt(path, dtype=int, delimiter=delimiter)
    except ValueError:
        # 혹시 .txt 파일이지만 콤마로 구분된 경우를 대비해 재시도
        print("Warning: Default loading failed. Retrying with delimiter=','...")
        data = np.loadtxt(path, dtype=int, delimiter=',')
        
    print(f"Dataset loaded. Shape: {data.shape}")
    return data

def get_model_output_dir(base_dir: str, model_type: str, conf: dict) -> str:
    """
    모델 설정에 따라 하위 폴더 이름을 생성합니다.
    """
    # 1. Sigma(s) 문자열 처리
    # sigmas가 리스트면 '0.1-1.0-10.0' 처럼 잇고, None이면 'auto'로 표시
    sigmas_val = conf.get('sigmas')
    if sigmas_val is None:
        sigma_str = "sigma_auto"
    elif isinstance(sigmas_val, list):
        # 리스트인 경우 값을 하이픈(-)으로 연결
        sigma_str = "sigmas_" + "-".join(str(s) for s in sigmas_val)
    else:
        sigma_str = f"sigma_{sigmas_val}"

    # 2. 모델별 폴더 이름 규칙 적용
    if model_type == 'iqp':
        # IQP: sigma + 초기화 전략
        init_strat = conf.get('init_strategy', 'random')
        folder_name = f"iqp_{sigma_str}_{init_strat}"
        
    elif model_type == 'fbm':
        # FBM: sigma + 레이어 수
        n_layers = conf.get('n_layers', 0)
        folder_name = f"fbm_{sigma_str}_layers_{n_layers}"
        
    else:
        # 그 외 (예외 처리)
        folder_name = f"{model_type}_default"

    # 최종 경로 반환 (예: results/experiment_name/iqp_sigmas_0.1-1.0_random)
    return os.path.join(base_dir, folder_name)

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_iqp_model(cfg: Dict[str, Any], dataset: np.ndarray) -> IQPModel:
    icfg = IQPConfig(
        n_qubits=cfg["n_qubits"],
        locality=cfg.get("locality", 2),
        n_ops=cfg.get("n_ops", 1000),
        n_samples=cfg.get("n_samples", 1000),
        stepsize=cfg.get("stepsize", 0.01),
        use_sparse=cfg.get("use_sparse", False),
        seed=cfg.get("seed"),
        
        # [수정] sigma -> sigmas로 변경 및 추가 설정 반영
        sigmas=cfg.get("sigmas"),
        init_strategy=cfg.get("init_strategy", "random"),
        init_scale=cfg.get("init_scale", 1.0)
    )
    return IQPModel(icfg, dataset)


def build_fbm_model(cfg: Dict[str, Any], dataset: np.ndarray) -> FBMModel:
    fcfg = FBMConfig(
        N=cfg["N"],
        n_layers=cfg.get("n_layers", 10),
        learning_rate=cfg.get("learning_rate", 1e-3),
        no_of_Z_samples=cfg.get("no_of_Z_samples", 1000),
        length_cutoff=cfg.get("length_cutoff", 2),
        # [수정] sigmas 설정 및 lib_path 추가
        sigmas=cfg.get("sigmas"),
        seed=cfg.get("seed"),
        src_module=cfg.get("src_module", "src"),
        lib_path=cfg.get("lib_path") # 외부 라이브러리 경로
    )
    return FBMModel(fcfg, dataset)


# ---------------------------------------------------------------------
# Core experiment logic
# ---------------------------------------------------------------------

def run_for_model(
    model_name: str,
    model,
    fla_cfg: Dict[str, Any],
    outdir: Path,
    logger,
):
    logger.info(f"Running experiments for model='{model_name}'")
    # model_name으로 또 하위 폴더를 만들지 않고, 전달받은 outdir(이미 규칙대로 생성됨)에 바로 저장
    model_dir = ensure_dir(outdir) 

    # ------------------ Random walk ------------------
    rw_cfg = fla_cfg.get("random_walk", {})
    n_steps = rw_cfg.get("n_steps", 200)
    step_size = rw_cfg.get("step_size", 0.1)

    logger.info(f"[{model_name}] Random walk: n_steps={n_steps}, step_size={step_size}")
    rw_res = random_walk(
        model=model,
        n_steps=n_steps,
        step_size=step_size,
        seed=rw_cfg.get("seed", 123),
    )

    np.savez_compressed(
        model_dir / "random_walk.npz",
        params_history=rw_res.params_history,
        loss_history=rw_res.loss_history,
    )

    plot_random_walk(rw_res.loss_history, title=f"{model_name} random walk")
    plt.savefig(model_dir / "random_walk_loss.png")
    plt.close()

    # ------------------ Gradient stats ------------------
    gs_cfg = fla_cfg.get("gradient_stats", {})
    n_samples = gs_cfg.get("n_samples", 64)
    logger.info(f"[{model_name}] Gradient stats: n_samples={n_samples}")

    from qlandscape.fla.gradient_stats import sample_gradient_stats
    gstats = sample_gradient_stats(
        model=model,
        n_samples=n_samples,
        seed=gs_cfg.get("seed", 456),
    )

    np.savez_compressed(
        model_dir / "gradient_stats.npz",
        norms=gstats.norms,
        mean_norm=gstats.mean_norm,
        std_norm=gstats.std_norm,
    )

    plot_gradient_norm_hist(gstats.norms, title=f"{model_name} grad norms")
    plt.savefig(model_dir / "gradient_norm_hist.png")
    plt.close()

    # ------------------ Local minima ------------------
    lm_cfg = fla_cfg.get("local_minima", {})
    n_starts = lm_cfg.get("n_starts", 32)
    gd_step = lm_cfg.get("step_size", 0.01)
    max_iters = lm_cfg.get("max_iters", 200)
    tol_grad = lm_cfg.get("tol_grad", 1e-6)
    merge_tol = lm_cfg.get("merge_tol", 1e-2)

    logger.info(
        f"[{model_name}] Local minima: n_starts={n_starts}, step_size={gd_step}, "
        f"max_iters={max_iters}, tol_grad={tol_grad}, merge_tol={merge_tol}"
    )

    from qlandscape.fla.local_minima import multi_start_minima
    minima = multi_start_minima(
        model=model,
        n_starts=n_starts,
        step_size=gd_step,
        max_iters=max_iters,
        tol_grad=tol_grad,
        merge_tol=merge_tol,
        seed=lm_cfg.get("seed", 789),
    )

    # pack minima into arrays for saving
    params_list = [m.params for m in minima]
    losses = np.array([m.loss for m in minima], dtype=float)
    basin_sizes = np.array([m.basin_size for m in minima], dtype=int)

    # we store params as a ragged list via np.savez (object) to avoid boxing
    # or just as object array
    np.savez_compressed(
        model_dir / "local_minima.npz",
        params=np.array(params_list, dtype=object), # Ragged array 대응
        losses=losses,
        basin_sizes=basin_sizes,
    )

    # ------------------ 1D slice between two minima ------------------
    if len(minima) >= 2:
        logger.info(f"[{model_name}] Computing 1D slice between two minima")
        theta_a = minima[0].params
        theta_b = minima[1].params
        ts, losses_slice = line_interpolation_loss(model, theta_a, theta_b, num_points=50)

        np.savez_compressed(
            model_dir / "line_slice.npz",
            t=ts,
            losses=losses_slice,
        )

        plot_line_slice(ts, losses_slice, title=f"{model_name} line slice")
        plt.savefig(model_dir / "line_slice.png")
        plt.close()

    # ------------------ 2D slice around best minimum ------------------
    best_idx = int(np.argmin(losses)) if len(minima) > 0 else None
    if best_idx is not None:
        logger.info(f"[{model_name}] Computing 2D slice around best minimum")
        theta0 = minima[best_idx].params
        rng = np.random.default_rng(2025)
        d = theta0.shape[0]
        dir1 = rng.normal(size=(d,))
        dir2 = rng.normal(size=(d,))

        from qlandscape.fla.line_plots import plane_slice_loss
        us, vs, Z = plane_slice_loss(
            model,
            theta0,
            dir1,
            dir2,
            grid_size=20,
            span=0.5,
        )

        np.savez_compressed(
            model_dir / "plane_slice.npz",
            us=us,
            vs=vs,
            Z=Z,
        )

        plot_plane_slice(us, vs, Z, title=f"{model_name} 2D slice")
        plt.savefig(model_dir / "plane_slice.png")
        plt.close()

    logger.info(f"[{model_name}] Done. Results saved in {model_dir}")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Fitness Landscape Analysis for IQP / FBM models."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (e.g., experiments/config_isingsmall.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["iqp", "fbm", "both"],
        default="both",
        help="Which model(s) to run: iqp, fbm, or both",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Base output directory (default: results/<experiment_name>)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg_path = Path(args.config)

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    exp_name = cfg.get("experiment_name", cfg_path.stem)

    # logger
    logger = setup_logger(name=f"qlandscape.{exp_name}")

    # global seed (optional)
    global_seed = cfg.get("seed")
    set_global_seed(global_seed)

    # Base output dir
    base_outdir = args.outdir or os.path.join("results", exp_name)
    # base_outdir 자체는 여기서 만들지 않아도 됨 (하위 폴더 생성 시 자동 생성)
    
    # dataset
    ds_cfg = cfg.get("dataset", {})
    data_path = ds_cfg["path"]
    logger.info(f"Loading dataset from {data_path}")
    dataset = load_dataset(data_path)
    logger.info(f"Dataset shape: {dataset.shape}")

    fla_cfg = cfg.get("fla", {})

    # models to run
    model_choice: ModelChoice = args.model 

    # -------------------------------------------------------------------------
    # [수정] Sigma Scan 반복문 추가
    # 원하는 Sigma 범위를 여기서 설정하세요 (예: 1.3부터 2.9까지 0.2 간격)
    # -------------------------------------------------------------------------
    # np.arange(시작, 끝, 간격) -> [1.3, 1.5, ..., 2.9]
    # 부동소수점 오차를 줄이기 위해 round 처리
    target_sigmas = [[0.6, 1.3]]
    #[round(s, 2) for s in np.arange(1.5, 2.9, 0.1)] 1.3 ~ 3.0
    print(f"\n[Experiment] Starting Sigma Scan: {target_sigmas}\n")

    for current_sigma in target_sigmas:
        logger.info(f"=== Starting Experiment for Sigma = {current_sigma} ===")

        # IQP
        if model_choice in ("iqp", "both"):
            if "iqp" not in cfg:
                logger.warning("Config has no 'iqp' section, skipping IQP model.")
            else:
                # [중요] 기존 cfg["iqp"]를 복사해서 사용 (원본 보존)
                iqp_conf = cfg["iqp"].copy()
                
                if isinstance(current_sigma, list):
                    # 이미 리스트인 경우 ([1.3, 2.9]) -> 그대로 할당
                    iqp_conf['sigmas'] = current_sigma
                else:
                    # 단일 숫자인 경우 (2.9) -> 리스트로 감싸서 할당 ([2.9])
                    iqp_conf['sigmas'] = [current_sigma]
                # 1. 동적 폴더 경로 생성
                iqp_out_dir = get_model_output_dir(base_outdir, 'iqp', iqp_conf)
                iqp_out_path = ensure_dir(iqp_out_dir)
                logger.info(f"[IQP] Saving results to: {iqp_out_path}")
            
                # 2. 모델 빌드 및 실행
                iqp_model = build_iqp_model(iqp_conf, dataset)
                run_for_model("iqp", iqp_model, fla_cfg, iqp_out_path, logger)

        # FBM
        if model_choice in ("fbm", "both"):
            if "fbm" not in cfg:
                logger.warning("Config has no 'fbm' section, skipping FBM model.")
            else:
                # [중요] 기존 cfg["fbm"] 복사
                fbm_conf = cfg["fbm"].copy()
                
                if isinstance(current_sigma, list):
                    # 이미 리스트인 경우 ([1.3, 2.9]) -> 그대로 할당
                    fbm_conf['sigmas'] = current_sigma
                else:
                    # 단일 숫자인 경우 (2.9) -> 리스트로 감싸서 할당 ([2.9])
                    fbm_conf['sigmas'] = [current_sigma]
                # 1. 동적 폴더 경로 생성
                fbm_out_dir = get_model_output_dir(base_outdir, 'fbm', fbm_conf)
                fbm_out_path = ensure_dir(fbm_out_dir)
                logger.info(f"[FBM] Saving results to: {fbm_out_path}")

                # 2. 모델 빌드 및 실행
                fbm_model = build_fbm_model(fbm_conf, dataset)
                run_for_model("fbm", fbm_model, fla_cfg, fbm_out_path, logger)

    logger.info("All requested experiments finished.")


if __name__ == "__main__":
    main()