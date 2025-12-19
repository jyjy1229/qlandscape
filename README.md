# qlandscape - Quantum Fitness Landscape Analysis

IQP와 FBM 모델의 Fitness Landscape를 분석하고 비교하는 소프트웨어 공학 프로젝트입니다.

## 기반 논문/코드

- **IQP 모델**: [scaling-gqml](https://github.com/XanaduAI/scaling-gqml)
- **FBM 모델**: [fbm-classical-training](https://github.com/...)

## 설치

### 1. 의존성 설치

```bash
cd qlandscape
pip install -r requirements.txt
```

### 2. 기반 코드 설정

#### IQPopt (IQP 모델용)
```bash
pip install git+https://github.com/XanaduAI/iqpopt.git
```

#### fbm-classical-training (FBM 모델용)
```bash
# fbm-classical-training 저장소를 클론
git clone <fbm-classical-training-repo-url> ../fbm-classical-training

# PYTHONPATH에 추가
export PYTHONPATH="${PYTHONPATH}:$(pwd)/../fbm-classical-training"
```

### 3. 샘플 데이터 생성 (테스트용)

```bash
python scripts/generate_sample_data.py --outdir ./data
```

## 사용법

### 실험 실행

```bash
# IQP와 FBM 모두 실행
python run_experiment.py --config experiments/config_ising.yaml --model both

# IQP만 실행
python run_experiment.py --config experiments/config_ising.yaml --model iqp
python run_experiment.py --config experiments/config_molecular.yaml --model iqp
python run_experiment.py --config experiments/config_genesequence.yaml --model iqp
# FBM만 실행
python run_experiment.py --config experiments/config_ising.yaml --model fbm
```
# GA 실행
cd /root/qlandscape
python fla/ga_sigma.py \
    --config experiments/config_ising.yaml \
    --model iqp \
    --generations 30 \
    --pop-size 16 \
    --inner-steps 50

### 결과 출력

결과는 `results/<experiment_name>/` 디렉토리에 저장됩니다:

```
results/ising_small_iqp_fbm/
├── iqp/
│   ├── random_walk.npz          # Random walk 궤적
│   ├── random_walk_loss.png     # Loss 시각화
│   ├── gradient_stats.npz       # Gradient 통계
│   ├── gradient_norm_hist.png   # Gradient norm 히스토그램
│   ├── local_minima.npz         # 로컬 미니마 정보
│   ├── line_slice.npz           # 1D loss slice
│   ├── line_slice.png
│   ├── plane_slice.npz          # 2D loss slice
│   └── plane_slice.png
└── fbm/
    └── (동일한 구조)
```

## FLA (Fitness Landscape Analysis) 기법

### 1. Random Walk
파라미터 공간에서 Gaussian random walk를 수행하여 landscape의 거칠기를 분석합니다.

### 2. Gradient Statistics
랜덤 파라미터 점에서 gradient norm을 샘플링하여 vanishing gradient 문제를 분석합니다.

### 3. Multi-start Local Minima
여러 시작점에서 gradient descent를 수행하여 local minima의 분포와 basin 크기를 분석합니다.

### 4. 1D/2D Loss Slices
두 minima 사이의 1D interpolation과 minimum 주변의 2D slice를 시각화합니다.

## 프로젝트 구조

```
qlandscape/
├── run_experiment.py      # 메인 실험 실행 스크립트
├── models/
│   ├── iqp_model.py       # IQP 모델 래퍼
│   └── fbm_model.py       # FBM 모델 래퍼
├── fla/
│   ├── random_walk.py     # Random walk 분석
│   ├── gradient_stats.py  # Gradient 통계
│   ├── local_minima.py    # Multi-start 최적화
│   └── line_plots.py      # 1D/2D slice
├── utils/
│   ├── logging.py         # 로깅 유틸리티
│   ├── plotting.py        # 시각화
│   └── seed.py            # 재현성을 위한 seed 설정
├── experiments/
│   ├── config_isingsmall.yaml   # 12-qubit 설정
│   └── config_molecular.yaml    # 80-qubit 설정
├── scripts/
│   └── generate_sample_data.py  # 샘플 데이터 생성
└── data/
    ├── ising_small/       # 12-qubit Ising 데이터
    └── molecular/         # 80-qubit molecular 데이터
```

## Configuration 파일

YAML 형식의 configuration 파일로 실험을 제어합니다:

```yaml
experiment_name: my_experiment

dataset:
  path: ./data/ising_small/train.npy
  n_bits: 12

iqp:
  n_qubits: 12
  locality: 2
  n_ops: 1000
  n_samples: 1000

fbm:
  N: 3  # N * 4 = n_bits
  n_layers: 5
  no_of_Z_samples: 500

fla:
  random_walk:
    n_steps: 200
    step_size: 0.1
  gradient_stats:
    n_samples: 64
  local_minima:
    n_starts: 32
    step_size: 0.01
```

## 라이선스

MIT License

python summarize_fla_results.py --dataset /root/qlandscape/results/gene_sequence__iqp_fbm --out /root/qlandscape/results_summarized
python summarize_fla_results.py --dataset /root/qlandscape/results/molecular_iqp_fbm --out /root/qlandscape/results_summarized
python summarize_fla_results.py --dataset /root/qlandscape/results/ising__iqp_fbm --out /root/qlandscape/results_summarized
