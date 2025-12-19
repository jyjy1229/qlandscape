import argparse
import numpy as np
from pathlib import Path
import sys

# iqpopt가 설치된 환경이어야 합니다.
try:
    from iqpopt.gen_qml.utils import median_heuristic
except ImportError:
    print("Error: 'iqpopt' package not found.")
    print("Please make sure you are in the correct conda environment (e.g., miniconda3).")
    sys.exit(1)

def load_dataset(path: str) -> np.ndarray:
    """데이터셋 로드 (CSV/TXT 자동 처리 및 정수 변환)"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
        
    print(f"Loading from: {path}")
    
    # 확장자 기반 구분자 설정
    delimiter = ',' if p.suffix == '.csv' else None
    
    try:
        # float로 읽은 뒤 int로 변환 (안전한 방법)
        data = np.loadtxt(path, delimiter=delimiter).astype(np.int32)
    except ValueError:
        # 실패 시 콤마로 재시도
        print(" -> Default load failed, retrying with comma delimiter...")
        data = np.loadtxt(path, delimiter=',').astype(np.int32)
        
    print(f" -> Shape: {data.shape}")
    return data
# python check_sigma.py /root/qlandscape/data/molecular/training_set.txt
def main():
    parser = argparse.ArgumentParser(description="Calculate optimal Sigma using iqpopt median_heuristic.")
    parser.add_argument("data_path", type=str, help="Path to dataset file (.txt or .csv)")
    parser.add_argument("--samples", type=int, default=2000, help="Number of samples to use for calculation (default: 2000)")
    args = parser.parse_args()

    # 1. 데이터 로드
    data = load_dataset(args.data_path)
    n_bits = data.shape[1]

    # 2. 샘플링 (데이터가 너무 크면 속도를 위해 일부만 사용)
    # iqpopt의 median_heuristic도 O(N^2) 연산이므로 5만개를 다 넣으면 느릴 수 있음
    if len(data) > args.samples:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(data), args.samples, replace=False)
        subset = data[indices]
        print(f" -> Subsampled {args.samples} points for fast calculation.")
    else:
        subset = data

    # 3. iqpopt 내장 함수로 계산
    print("\nCalculating Median Heuristic using iqpopt...")
    
    # iqpopt의 median_heuristic은 거리의 중앙값(sigma)을 반환함
    # (일부 구현체는 sigma^2를 반환하기도 하나, iqpopt는 sigma 자체를 반환)
    base_sigma = float(median_heuristic(subset))

    # 4. 결과 및 추천 조합 출력
    print("\n" + "="*50)
    print(f" 📊 Analysis Result for {n_bits}-bit Data")
    print("="*50)
    print(f"✅ Base Sigma (Natural Scale, h):  {base_sigma:.4f}")
    print("-" * 50)
    
    # 전략적 추천 값 계산
    # 논문(Ising) 비율: 0.6 (약 0.5h) / 1.3 (약 1.0h)
    fine_sigma = base_sigma * 0.5   # 디테일 (High-order correlations)
    coarse_sigma = base_sigma * 2.0 # 전체 윤곽 (Low-order correlations)
    
    print("💡 Recommended 'Forest & Trees' Configuration:")
    print(f"   [1] Fine Detail (0.5 * h):   {fine_sigma:.4f}")
    print(f"   [2] Balanced    (1.0 * h):   {base_sigma:.4f}")
    print(f"   [3] Global      (2.0 * h):   {coarse_sigma:.4f}")
    
    print("\n📋 YAML Config Snippet:")
    print(f"sigmas: [{round(fine_sigma, 2)}, {round(base_sigma, 2)}]")
    print(f"# Or wider range:")
    print(f"sigmas: [{round(fine_sigma, 2)}, {round(base_sigma, 2)}, {round(coarse_sigma, 2)}]")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()