from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, List

import numpy as np


def _as_float_list(x: Any) -> List[float]:
    """npz에서 꺼낸 object/array/스칼라를 float 리스트로 바꿔준다."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return [float(arr)]
    return [float(v) for v in arr.ravel()]


def export_gradient_stats(npz_path: Path, out_csv: Path) -> None:
    print(f"[gradient] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    dataset = data["dataset"]
    group = data["group"]
    model_type = data["model_type"]
    config_id = data["config_id"]
    sigmas = data["sigmas"]
    init_strategy = data["init_strategy"]
    n_layers = data["n_layers"]
    norms_obj = data["norms"]  # object array: each entry is 1D array of norms

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "model_type",
                "config_id",
                "init_strategy",
                "n_layers",
                "sigmas",  # pipe-separated string
                "n_samples",
                "mean_norm",
                "std_norm",
                "p25_norm",
                "p50_norm",
                "p75_norm",
                "max_norm",
            ]
        )

        n_cfg = len(config_id)
        for i in range(n_cfg):
            norms = np.asarray(norms_obj[i], dtype=float)
            if norms.size == 0:
                # 빈 경우 방어
                n_samples = 0
                mean_norm = std_norm = p25 = p50 = p75 = max_norm = np.nan
            else:
                n_samples = norms.size
                mean_norm = float(norms.mean())
                std_norm = float(norms.std(ddof=1)) if n_samples > 1 else 0.0
                p25, p50, p75 = np.percentile(norms, [25, 50, 75])
                max_norm = float(norms.max())

            sigma_list = _as_float_list(sigmas[i])
            sigma_str = "|".join(f"{s:.6g}" for s in sigma_list)

            writer.writerow(
                [
                    str(dataset[i]),
                    str(group[i]),
                    str(model_type[i]),
                    str(config_id[i]),
                    str(init_strategy[i]),
                    int(n_layers[i]),
                    sigma_str,
                    int(n_samples),
                    mean_norm,
                    std_norm,
                    p25,
                    p50,
                    p75,
                    max_norm,
                ]
            )

    print(f"[gradient] wrote {out_csv}")


def export_random_walk(npz_path: Path, out_csv: Path) -> None:
    print(f"[random_walk] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    dataset = data["dataset"]
    group = data["group"]
    model_type = data["model_type"]
    config_id = data["config_id"]
    sigmas = data["sigmas"]
    init_strategy = data["init_strategy"]
    n_layers = data["n_layers"]
    loss_histories = data["loss_histories"]  # object array

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "model_type",
                "config_id",
                "init_strategy",
                "n_layers",
                "sigmas",
                "n_steps",
                "initial_loss",
                "final_loss",
                "mean_loss",
                "min_loss",
                "max_loss",
                "mean_delta_loss",
                "std_delta_loss",
            ]
        )

        n_cfg = len(config_id)
        for i in range(n_cfg):
            loss = np.asarray(loss_histories[i], dtype=float)
            if loss.size == 0:
                n_steps = 0
                init_loss = final_loss = mean_loss = min_loss = max_loss = np.nan
                mean_delta = std_delta = np.nan
            else:
                n_steps = loss.size - 1
                init_loss = float(loss[0])
                final_loss = float(loss[-1])
                mean_loss = float(loss.mean())
                min_loss = float(loss.min())
                max_loss = float(loss.max())
                if n_steps > 0:
                    deltas = np.diff(loss)
                    mean_delta = float(deltas.mean())
                    std_delta = float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0
                else:
                    mean_delta = std_delta = np.nan

            sigma_list = _as_float_list(sigmas[i])
            sigma_str = "|".join(f"{s:.6g}" for s in sigma_list)

            writer.writerow(
                [
                    str(dataset[i]),
                    str(group[i]),
                    str(model_type[i]),
                    str(config_id[i]),
                    str(init_strategy[i]),
                    int(n_layers[i]),
                    sigma_str,
                    int(n_steps),
                    init_loss,
                    final_loss,
                    mean_loss,
                    min_loss,
                    max_loss,
                    mean_delta,
                    std_delta,
                ]
            )

    print(f"[random_walk] wrote {out_csv}")


def export_local_minima(npz_path: Path, out_csv: Path) -> None:
    print(f"[local_minima] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    dataset = data["dataset"]
    group = data["group"]
    model_type = data["model_type"]
    config_id = data["config_id"]
    sigmas = data["sigmas"]
    init_strategy = data["init_strategy"]
    n_layers = data["n_layers"]
    minima_losses = data["minima_losses"]  # object array
    minima_basins = data["minima_basins"]  # object array

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "model_type",
                "config_id",
                "init_strategy",
                "n_layers",
                "sigmas",
                "n_minima",
                "best_loss",
                "mean_min_loss",
                "std_min_loss",
                "median_min_loss",
                "mean_basin_size",
                "std_basin_size",
                "max_basin_size",
            ]
        )

        n_cfg = len(config_id)
        for i in range(n_cfg):
            losses = np.asarray(minima_losses[i], dtype=float)
            basins = np.asarray(minima_basins[i], dtype=float)

            if losses.size == 0:
                n_minima = 0
                best_loss = mean_min = std_min = med_min = np.nan
                mean_b = std_b = max_b = np.nan
            else:
                n_minima = losses.size
                best_loss = float(losses.min())
                mean_min = float(losses.mean())
                std_min = float(losses.std(ddof=1)) if n_minima > 1 else 0.0
                med_min = float(np.median(losses))

                if basins.size == 0:
                    mean_b = std_b = max_b = np.nan
                else:
                    mean_b = float(basins.mean())
                    std_b = float(basins.std(ddof=1)) if basins.size > 1 else 0.0
                    max_b = float(basins.max())

            sigma_list = _as_float_list(sigmas[i])
            sigma_str = "|".join(f"{s:.6g}" for s in sigma_list)

            writer.writerow(
                [
                    str(dataset[i]),
                    str(group[i]),
                    str(model_type[i]),
                    str(config_id[i]),
                    str(init_strategy[i]),
                    int(n_layers[i]),
                    sigma_str,
                    int(n_minima),
                    best_loss,
                    mean_min,
                    std_min,
                    med_min,
                    mean_b,
                    std_b,
                    max_b,
                ]
            )

    print(f"[local_minima] wrote {out_csv}")


def export_line_slices(npz_path: Path, out_csv: Path) -> None:
    print(f"[line_slices] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    dataset = data["dataset"]
    group = data["group"]
    model_type = data["model_type"]
    config_id = data["config_id"]
    sigmas = data["sigmas"]
    init_strategy = data["init_strategy"]
    n_layers = data["n_layers"]
    t_obj = data["t"]
    losses_obj = data["losses"]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "model_type",
                "config_id",
                "init_strategy",
                "n_layers",
                "sigmas",
                "n_points",
                "t0",
                "t1",
                "loss_t0",
                "loss_t1",
                "min_loss_on_line",
                "max_loss_on_line",
                "quad_a",
                "quad_b",
                "quad_c",  # L(t) ≈ a + b t + c t^2
            ]
        )

        n_cfg = len(config_id)
        for i in range(n_cfg):
            t = np.asarray(t_obj[i], dtype=float)
            l = np.asarray(losses_obj[i], dtype=float)

            if t.size == 0 or l.size == 0:
                n_points = 0
                t0 = t1 = loss0 = loss1 = np.nan
                min_l = max_l = np.nan
                a = b = c = np.nan
            else:
                n_points = t.size
                t0, t1 = float(t[0]), float(t[-1])
                loss0, loss1 = float(l[0]), float(l[-1])
                min_l = float(l.min())
                max_l = float(l.max())

                if n_points >= 3:
                    # 2차 다항식 피팅
                    coeffs = np.polyfit(t, l, 2)  # [c, b, a] 순서
                    c, b, a = [float(v) for v in coeffs]
                else:
                    a = b = c = np.nan

            sigma_list = _as_float_list(sigmas[i])
            sigma_str = "|".join(f"{s:.6g}" for s in sigma_list)

            writer.writerow(
                [
                    str(dataset[i]),
                    str(group[i]),
                    str(model_type[i]),
                    str(config_id[i]),
                    str(init_strategy[i]),
                    int(n_layers[i]),
                    sigma_str,
                    int(n_points),
                    t0,
                    t1,
                    loss0,
                    loss1,
                    min_l,
                    max_l,
                    a,
                    b,
                    c,
                ]
            )

    print(f"[line_slices] wrote {out_csv}")


def export_plane_slices(npz_path: Path, out_csv: Path) -> None:
    print(f"[plane_slices] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    dataset = data["dataset"]
    group = data["group"]
    model_type = data["model_type"]
    config_id = data["config_id"]
    sigmas = data["sigmas"]
    init_strategy = data["init_strategy"]
    n_layers = data["n_layers"]
    us_obj = data["us"]
    vs_obj = data["vs"]
    Z_obj = data["Z"]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "dataset",
                "group",
                "model_type",
                "config_id",
                "init_strategy",
                "n_layers",
                "sigmas",
                "grid_size_u",
                "grid_size_v",
                "center_u",
                "center_v",
                "center_loss",
                "min_loss_plane",
                "max_loss_plane",
                "h11",
                "h22",
                "h12",
                "eigval_max",
                "eigval_min",
            ]
        )

        n_cfg = len(config_id)
        for i in range(n_cfg):
            us = np.asarray(us_obj[i], dtype=float)
            vs = np.asarray(vs_obj[i], dtype=float)
            Z = np.asarray(Z_obj[i], dtype=float)

            if us.size == 0 or vs.size == 0 or Z.size == 0:
                gu = gv = 0
                cu = cv = center_loss = minZ = maxZ = np.nan
                h11 = h22 = h12 = eigmax = eigmin = np.nan
            else:
                gu, gv = us.size, vs.size
                minZ = float(Z.min())
                maxZ = float(Z.max())

                # 중심 인덱스
                iu = gu // 2
                iv = gv // 2
                cu = float(us[iu])
                cv = float(vs[iv])
                center_loss = float(Z[iu, iv])

                # 2차 곡률 근사 (finite difference)
                if gu >= 3 and gv >= 3 and 0 < iu < gu - 1 and 0 < iv < gv - 1:
                    du = float(us[1] - us[0])
                    dv = float(vs[1] - vs[0])

                    f_u_plus = float(Z[iu + 1, iv])
                    f_u_minus = float(Z[iu - 1, iv])
                    f_v_plus = float(Z[iu, iv + 1])
                    f_v_minus = float(Z[iu, iv - 1])

                    h11 = (f_u_plus - 2 * center_loss + f_u_minus) / (du ** 2)
                    h22 = (f_v_plus - 2 * center_loss + f_v_minus) / (dv ** 2)

                    # mixed derivative
                    f_pp = float(Z[iu + 1, iv + 1])
                    f_pm = float(Z[iu + 1, iv - 1])
                    f_mp = float(Z[iu - 1, iv + 1])
                    f_mm = float(Z[iu - 1, iv - 1])
                    h12 = (f_pp - f_pm - f_mp + f_mm) / (4 * du * dv)

                    H = np.array([[h11, h12], [h12, h22]], dtype=float)
                    eigvals = np.linalg.eigvalsh(H)
                    eigmin = float(eigvals[0])
                    eigmax = float(eigvals[1])
                else:
                    h11 = h22 = h12 = eigmax = eigmin = np.nan

            sigma_list = _as_float_list(sigmas[i])
            sigma_str = "|".join(f"{s:.6g}" for s in sigma_list)

            writer.writerow(
                [
                    str(dataset[i]),
                    str(group[i]),
                    str(model_type[i]),
                    str(config_id[i]),
                    str(init_strategy[i]),
                    int(n_layers[i]),
                    sigma_str,
                    int(gu),
                    int(gv),
                    cu,
                    cv,
                    center_loss,
                    minZ,
                    maxZ,
                    h11,
                    h22,
                    h12,
                    eigmax,
                    eigmin,
                ]
            )

    print(f"[plane_slices] wrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert FLA summary npz files into CSV summaries that ChatGPT can read.\n"
            "Example:\n"
            "  python export_fla_summaries_to_csv.py \\\n"
            "      --dir /root/qlandscape/results_summarized \\\n"
            "      --suffix gene\n"
        )
    )
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="summary npz 파일들이 있는 디렉토리 (예: /root/qlandscape/results_summarized)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        required=True,
        help="파일 이름에 들어가는 dataset suffix (예: gene, ising, molecular)",
    )
    args = parser.parse_args()

    base = Path(args.dir).resolve()
    suf = args.suffix

    # 입력 npz 경로들
    grad_npz = base / f"gradient_stats_summary_{suf}.npz"
    rw_npz = base / f"random_walk_summary_{suf}.npz"
    lm_npz = base / f"local_minima_summary_{suf}.npz"
    line_npz = base / f"line_slices_summary_{suf}.npz"
    plane_npz = base / f"plane_slices_summary_{suf}.npz"

    # 출력 csv 경로들
    grad_csv = base / f"gradient_stats_{suf}.csv"
    rw_csv = base / f"random_walk_{suf}.csv"
    lm_csv = base / f"local_minima_{suf}.csv"
    line_csv = base / f"line_slices_{suf}.csv"
    plane_csv = base / f"plane_slices_{suf}.csv"

    if grad_npz.exists():
        export_gradient_stats(grad_npz, grad_csv)
    else:
        print(f"[gradient] {grad_npz} not found, skipping.")

    if rw_npz.exists():
        export_random_walk(rw_npz, rw_csv)
    else:
        print(f"[random_walk] {rw_npz} not found, skipping.")

    if lm_npz.exists():
        export_local_minima(lm_npz, lm_csv)
    else:
        print(f"[local_minima] {lm_npz} not found, skipping.")

    if line_npz.exists():
        export_line_slices(line_npz, line_csv)
    else:
        print(f"[line_slices] {line_npz} not found, skipping.")

    if plane_npz.exists():
        export_plane_slices(plane_npz, plane_csv)
    else:
        print(f"[plane_slices] {plane_npz} not found, skipping.")


if __name__ == "__main__":
    main()
