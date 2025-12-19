# Data Directory

이 디렉토리에 실험용 데이터셋을 저장하세요.

## 데이터셋 형식

### Ising Small (12 qubits)
- 파일: `ising_small/train.npy`
- 형식: NumPy 배열, shape `(N_samples, 12)`, dtype `int32`
- 값: 0 또는 1 (스핀 상태)

### Molecular (80 qubits)
- 파일: `molecular/training_set.txt`
- 형식: 텍스트 파일, 각 행이 하나의 샘플
- 값: 공백으로 구분된 0과 1

## 샘플 데이터 생성

테스트용 랜덤 데이터를 생성하려면:

```python
import numpy as np

# Ising small (12 qubits)
np.save('data/ising_small/train.npy', 
        np.random.randint(0, 2, size=(1000, 12)).astype(np.int32))

# Molecular (80 qubits)
data = np.random.randint(0, 2, size=(1000, 80))
np.savetxt('data/molecular/training_set.txt', data, fmt='%d')
```

## 실제 데이터

- Ising 데이터: 2D Ising 모델에서 MCMC로 샘플링
- Molecular 데이터: fbm-classical-training 저장소의 `data/molecular/` 참조

