from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


# 각 실험 폴더 안에 있을 수 있는 metric npz 파일들
METRIC_FILES = [
    "gradient_stats.npz",
    "random_walk.npz",
    "local_minima.npz",
    "line_slice.npz",
    "plane_slice.npz",
]


@dataclass
class ExperimentMeta:
    dataset: str       # 예: "ising_iqp_fbm"
    group: str         # 예: "iqp_data_dependent_ising" 또는 "fbm_layer1_ising"
    model_type: str    # "iqp" or "fbm"
    config_dir: str    # 예: "iqp_sigmas_0.5_data_dependent"
    sigmas: np.ndarray # 1D float array (비어있을 수도 있음)
    init_strategy: str # "data_dependent", "random", FBM이면 ""
    n_layers: int      # FBM이면 1~5, IQP면 -1


def parse_sigma_part(sigma_part: str) -> np.ndarray:
    """
    'sigma_*' 또는 'sigmas_*' 문자열에서 sigma 리스트를 파싱.

    예:
        'sigma_auto'           -> []
        'sigma_0.6'            -> [0.6]
        'sigmas_0.6-1.3'       -> [0.6, 1.3]
        'sigmas_0.5-0.6-0.7'   -> [0.5, 0.6, 0.7]
    """
    sigma_part = sigma_part.strip()
    if sigma_part in ("sigma_auto", "sigmas_auto"):
        return np.array([], dtype=float)

    if sigma_part.startswith("sigmas_"):
        rest = sigma_part[len("sigmas_"):]
    elif sigma_part.startswith("sigma_"):
        rest = sigma_part[len("sigma_"):]
    else:
        # 혹시 prefix가 조금 다르면 전체를 숫자로 해석 시도
        rest = sigma_part

    if rest == "":
        return np.array([], dtype=float)

    values = []
    for piece in rest.split("-"):
        piece = piece.strip()
        if not piece:
            continue
        try:
            values.append(float(piece))
        except ValueError as exc:
            raise ValueError(
                f"Could not parse sigma value from '{piece}' in '{sigma_part}'"
            ) from exc

    return np.array(values, dtype=float)


def parse_experiment_meta(cfg_dir: Path, dataset_root: Path) -> ExperimentMeta:
    name = cfg_dir.name
    group = cfg_dir.parent.name
    dataset = dataset_root.name

    # ---------- IQP ----------
    if name.startswith("iqp_"):
        model_type = "iqp"
        base = name[len("iqp_"):]  # 예: 'sigmas_0.77-3.23_data_dependent'

        # 기본값
        init_strategy = ""
        sigma_part = base

        # 1) 우리가 실제로 쓰는 패턴들 먼저 처리
        if base.endswith("_data_dependent"):
            init_strategy = "data_dependent"
            sigma_part = base[: -len("_data_dependent")]
        elif base.endswith("_random"):
            init_strategy = "random"
            sigma_part = base[: -len("_random")]
        # (혹시 나중에 다른 suffix 생기면 여기 elif 추가하면 됨)
        else:
            # 2) fallback: 맨 끝 '_' 기준으로 잘라서 sigma_part / init_strategy 로 분해
            if "_" in base:
                sigma_part, init_strategy = base.rsplit("_", 1)
            else:
                sigma_part = base
                init_strategy = ""

        sigmas = parse_sigma_part(sigma_part)
        n_layers = -1
        return ExperimentMeta(dataset, group, model_type, name, sigmas, init_strategy, n_layers)

    # ---------- FBM (그대로 두면 됨) ----------
    if name.startswith("fbm_"):
        model_type = "fbm"
        base = name[len("fbm_"):]  # 예: 'sigmas_0.6-1.3_layers_3'
        token = "_layers_"
        if token not in base:
            raise ValueError(f"FBM experiment name '{name}' does not contain '{token}'")
        sigma_part, layer_str = base.split(token, 1)
        sigmas = parse_sigma_part(sigma_part)
        n_layers = int(layer_str)
        init_strategy = ""
        return ExperimentMeta(dataset, group, model_type, name, sigmas, init_strategy, n_layers)

    raise ValueError(f"Experiment directory name '{name}' does not start with 'iqp_' or 'fbm_'")



def discover_experiment_dirs(dataset_root: Path) -> List[Path]:
    """
    dataset_root 아래에서 실험 폴더들을 재귀적으로 찾는다.

    조건:
        - 폴더 이름이 'iqp_' 또는 'fbm_' 로 시작
        - 내부에 METRIC_FILES 중 최소 하나 이상 존재
    """
    exp_dirs: List[Path] = []
    for p in dataset_root.rglob("*"):
        if not p.is_dir():
            continue
        name = p.name
        if not (name.startswith("iqp_") or name.startswith("fbm_")):
            continue
        if any((p / fname).exists() for fname in METRIC_FILES):
            exp_dirs.append(p)
    exp_dirs.sort(key=lambda x: x.as_posix())
    return exp_dirs


# ---------- Metric별 요약 함수 ----------

def collect_gradient_stats(dataset_root: Path, out_path: Path) -> None:
    exp_dirs = discover_experiment_dirs(dataset_root)

    meta_list: List[ExperimentMeta] = []
    norms_list: List[np.ndarray] = []
    mean_list: List[float] = []
    std_list: List[float] = []

    for cfg_dir in exp_dirs:
        npz_path = cfg_dir / "gradient_stats.npz"
        if not npz_path.exists():
            continue
        meta = parse_experiment_meta(cfg_dir, dataset_root)
        data = np.load(npz_path, allow_pickle=True)
        norms = np.asarray(data["norms"], dtype=float)
        mean_norm = float(data["mean_norm"])
        std_norm = float(data["std_norm"])
        meta_list.append(meta)
        norms_list.append(norms)
        mean_list.append(mean_norm)
        std_list.append(std_norm)

    if not meta_list:
        print(f"[gradient_stats] No gradient_stats.npz found under {dataset_root}")
        return

    dataset = np.array([m.dataset for m in meta_list], dtype=object)
    group = np.array([m.group for m in meta_list], dtype=object)
    model_type = np.array([m.model_type for m in meta_list], dtype=object)
    config_id = np.array([m.config_dir for m in meta_list], dtype=object)
    sigmas = np.array([m.sigmas for m in meta_list], dtype=object)
    init_strategy = np.array([m.init_strategy for m in meta_list], dtype=object)
    n_layers = np.array([m.n_layers for m in meta_list], dtype=int)

    norms_arr = np.array(norms_list, dtype=object)
    mean_norm = np.array(mean_list, dtype=float)
    std_norm = np.array(std_list, dtype=float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dataset=dataset,
        group=group,
        model_type=model_type,
        config_id=config_id,
        sigmas=sigmas,
        init_strategy=init_strategy,
        n_layers=n_layers,
        norms=norms_arr,
        mean_norm=mean_norm,
        std_norm=std_norm,
    )
    print(f"[gradient_stats] Saved summary for {dataset_root.name} to {out_path}")


def collect_random_walk(dataset_root: Path, out_path: Path) -> None:
    exp_dirs = discover_experiment_dirs(dataset_root)

    meta_list: List[ExperimentMeta] = []
    loss_hist_list: List[np.ndarray] = []

    for cfg_dir in exp_dirs:
        npz_path = cfg_dir / "random_walk.npz"
        if not npz_path.exists():
            continue
        meta = parse_experiment_meta(cfg_dir, dataset_root)
        data = np.load(npz_path, allow_pickle=True)
        loss_hist = np.asarray(data["loss_history"], dtype=float)
        meta_list.append(meta)
        loss_hist_list.append(loss_hist)

    if not meta_list:
        print(f"[random_walk] No random_walk.npz found under {dataset_root}")
        return

    dataset = np.array([m.dataset for m in meta_list], dtype=object)
    group = np.array([m.group for m in meta_list], dtype=object)
    model_type = np.array([m.model_type for m in meta_list], dtype=object)
    config_id = np.array([m.config_dir for m in meta_list], dtype=object)
    sigmas = np.array([m.sigmas for m in meta_list], dtype=object)
    init_strategy = np.array([m.init_strategy for m in meta_list], dtype=object)
    n_layers = np.array([m.n_layers for m in meta_list], dtype=int)

    loss_histories = np.array(loss_hist_list, dtype=object)
    n_steps = np.array([len(h) - 1 for h in loss_hist_list], dtype=int)
    initial_loss = np.array([h[0] for h in loss_hist_list], dtype=float)
    final_loss = np.array([h[-1] for h in loss_hist_list], dtype=float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dataset=dataset,
        group=group,
        model_type=model_type,
        config_id=config_id,
        sigmas=sigmas,
        init_strategy=init_strategy,
        n_layers=n_layers,
        loss_histories=loss_histories,
        n_steps=n_steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
    )
    print(f"[random_walk] Saved summary for {dataset_root.name} to {out_path}")


def collect_local_minima(dataset_root: Path, out_path: Path) -> None:
    exp_dirs = discover_experiment_dirs(dataset_root)

    meta_list: List[ExperimentMeta] = []
    minima_losses_list: List[np.ndarray] = []
    minima_basins_list: List[np.ndarray] = []

    for cfg_dir in exp_dirs:
        npz_path = cfg_dir / "local_minima.npz"
        if not npz_path.exists():
            continue
        meta = parse_experiment_meta(cfg_dir, dataset_root)
        data = np.load(npz_path, allow_pickle=True)
        losses = np.asarray(data["losses"], dtype=float)
        basin_sizes = np.asarray(data["basin_sizes"], dtype=int)
        meta_list.append(meta)
        minima_losses_list.append(losses)
        minima_basins_list.append(basin_sizes)

    if not meta_list:
        print(f"[local_minima] No local_minima.npz found under {dataset_root}")
        return

    dataset = np.array([m.dataset for m in meta_list], dtype=object)
    group = np.array([m.group for m in meta_list], dtype=object)
    model_type = np.array([m.model_type for m in meta_list], dtype=object)
    config_id = np.array([m.config_dir for m in meta_list], dtype=object)
    sigmas = np.array([m.sigmas for m in meta_list], dtype=object)
    init_strategy = np.array([m.init_strategy for m in meta_list], dtype=object)
    n_layers = np.array([m.n_layers for m in meta_list], dtype=int)

    minima_losses = np.array(minima_losses_list, dtype=object)
    minima_basins = np.array(minima_basins_list, dtype=object)
    n_minima = np.array([len(x) for x in minima_losses_list], dtype=int)
    best_loss = np.array(
        [x.min() if len(x) > 0 else np.nan for x in minima_losses_list],
        dtype=float,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dataset=dataset,
        group=group,
        model_type=model_type,
        config_id=config_id,
        sigmas=sigmas,
        init_strategy=init_strategy,
        n_layers=n_layers,
        minima_losses=minima_losses,
        minima_basins=minima_basins,
        n_minima=n_minima,
        best_loss=best_loss,
    )
    print(f"[local_minima] Saved summary for {dataset_root.name} to {out_path}")


def collect_line_slices(dataset_root: Path, out_path: Path) -> None:
    exp_dirs = discover_experiment_dirs(dataset_root)

    meta_list: List[ExperimentMeta] = []
    t_list: List[np.ndarray] = []
    losses_list: List[np.ndarray] = []

    for cfg_dir in exp_dirs:
        npz_path = cfg_dir / "line_slice.npz"
        if not npz_path.exists():
            continue
        meta = parse_experiment_meta(cfg_dir, dataset_root)
        data = np.load(npz_path, allow_pickle=True)
        t = np.asarray(data["t"], dtype=float)
        losses = np.asarray(data["losses"], dtype=float)
        meta_list.append(meta)
        t_list.append(t)
        losses_list.append(losses)

    if not meta_list:
        print(f"[line_slice] No line_slice.npz found under {dataset_root}")
        return

    dataset = np.array([m.dataset for m in meta_list], dtype=object)
    group = np.array([m.group for m in meta_list], dtype=object)
    model_type = np.array([m.model_type for m in meta_list], dtype=object)
    config_id = np.array([m.config_dir for m in meta_list], dtype=object)
    sigmas = np.array([m.sigmas for m in meta_list], dtype=object)
    init_strategy = np.array([m.init_strategy for m in meta_list], dtype=object)
    n_layers = np.array([m.n_layers for m in meta_list], dtype=int)

    t_arr = np.array(t_list, dtype=object)
    losses_arr = np.array(losses_list, dtype=object)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dataset=dataset,
        group=group,
        model_type=model_type,
        config_id=config_id,
        sigmas=sigmas,
        init_strategy=init_strategy,
        n_layers=n_layers,
        t=t_arr,
        losses=losses_arr,
    )
    print(f"[line_slice] Saved summary for {dataset_root.name} to {out_path}")


def collect_plane_slices(dataset_root: Path, out_path: Path) -> None:
    exp_dirs = discover_experiment_dirs(dataset_root)

    meta_list: List[ExperimentMeta] = []
    us_list: List[np.ndarray] = []
    vs_list: List[np.ndarray] = []
    Z_list: List[np.ndarray] = []

    for cfg_dir in exp_dirs:
        npz_path = cfg_dir / "plane_slice.npz"
        if not npz_path.exists():
            continue
        meta = parse_experiment_meta(cfg_dir, dataset_root)
        data = np.load(npz_path, allow_pickle=True)
        us = np.asarray(data["us"], dtype=float)
        vs = np.asarray(data["vs"], dtype=float)
        Z = np.asarray(data["Z"], dtype=float)
        meta_list.append(meta)
        us_list.append(us)
        vs_list.append(vs)
        Z_list.append(Z)

    if not meta_list:
        print(f"[plane_slice] No plane_slice.npz found under {dataset_root}")
        return

    dataset = np.array([m.dataset for m in meta_list], dtype=object)
    group = np.array([m.group for m in meta_list], dtype=object)
    model_type = np.array([m.model_type for m in meta_list], dtype=object)
    config_id = np.array([m.config_dir for m in meta_list], dtype=object)
    sigmas = np.array([m.sigmas for m in meta_list], dtype=object)
    init_strategy = np.array([m.init_strategy for m in meta_list], dtype=object)
    n_layers = np.array([m.n_layers for m in meta_list], dtype=int)

    us_arr = np.array(us_list, dtype=object)
    vs_arr = np.array(vs_list, dtype=object)
    Z_arr = np.array(Z_list, dtype=object)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dataset=dataset,
        group=group,
        model_type=model_type,
        config_id=config_id,
        sigmas=sigmas,
        init_strategy=init_strategy,
        n_layers=n_layers,
        us=us_arr,
        vs=vs_arr,
        Z=Z_arr,
    )
    print(f"[plane_slice] Saved summary for {dataset_root.name} to {out_path}")


def summarize_dataset(dataset_root: Path, out_root: Path) -> None:
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {dataset_root}")

    dataset_name = dataset_root.name
    dataset_out = out_root / dataset_name
    dataset_out.mkdir(parents=True, exist_ok=True)

    print(f"[summarize_dataset] Processing dataset '{dataset_name}' under {dataset_root}")
    collect_gradient_stats(dataset_root, dataset_out / "gradient_stats_summary.npz")
    collect_random_walk(dataset_root, dataset_out / "random_walk_summary.npz")
    collect_local_minima(dataset_root, dataset_out / "local_minima_summary.npz")
    collect_line_slices(dataset_root, dataset_out / "line_slices_summary.npz")
    collect_plane_slices(dataset_root, dataset_out / "plane_slices_summary.npz")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize FLA .npz files for one or more datasets.\n"
            "Each DATASET is a directory like 'gene_sequence_iqp_fbm' or 'ising_iqp_fbm'.\n"
            "Example:\n"
            "  python summarize_dataset_fla.py \\\n"
            "      --dataset root/qlandscape/results/ising_iqp_fbm \\\n"
            "      --dataset root/qlandscape/results/gene_sequence_iqp_fbm \\\n"
            "      --out root/qlandscape/results_summarized\n"
        )
    )
    parser.add_argument(
        "--dataset",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to dataset root directories "
             "(e.g. root/qlandscape/results/ising_iqp_fbm)",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output base directory to store summary .npz files",
    )
    args = parser.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for ds_str in args.dataset:
        dataset_root = Path(ds_str).resolve()
        summarize_dataset(dataset_root, out_root)


if __name__ == "__main__":
    main()
