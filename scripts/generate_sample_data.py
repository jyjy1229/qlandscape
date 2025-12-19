#!/usr/bin/env python
# qlandscape/scripts/generate_sample_data.py
"""
샘플/테스트용 랜덤 데이터 생성 스크립트
실제 실험에서는 Ising 모델 또는 molecular 데이터를 사용하세요.
"""

import argparse
import os
from pathlib import Path

import numpy as np


def generate_ising_small(n_samples: int = 1000, n_qubits: int = 12, seed: int = 42):
    """12-qubit Ising 모델 테스트용 랜덤 데이터 생성"""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, size=(n_samples, n_qubits), dtype=np.int32)
    return data


def generate_molecular(n_samples: int = 1000, n_qubits: int = 80, seed: int = 42):
    """80-qubit molecular 테스트용 랜덤 데이터 생성"""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, size=(n_samples, n_qubits), dtype=np.int32)
    return data


def main():
    parser = argparse.ArgumentParser(description="Generate sample data for qlandscape")
    parser.add_argument("--outdir", type=str, default="./data", help="Output directory")
    parser.add_argument("--n_samples", type=int, default=1000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    outdir = Path(args.outdir)

    # Ising small
    ising_dir = outdir / "ising_small"
    ising_dir.mkdir(parents=True, exist_ok=True)
    ising_data = generate_ising_small(args.n_samples, 12, args.seed)
    np.save(ising_dir / "train.npy", ising_data)
    print(f"Created {ising_dir / 'train.npy'} with shape {ising_data.shape}")

    # Molecular
    mol_dir = outdir / "molecular"
    mol_dir.mkdir(parents=True, exist_ok=True)
    mol_data = generate_molecular(args.n_samples, 80, args.seed + 1)
    np.savetxt(mol_dir / "training_set.txt", mol_data, fmt="%d")
    print(f"Created {mol_dir / 'training_set.txt'} with shape {mol_data.shape}")


if __name__ == "__main__":
    main()

