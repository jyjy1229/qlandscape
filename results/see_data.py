import numpy as np
import os

# 파일 경로 설정 (사용자의 실제 파일 경로로 수정하세요)
file_path = '/root/qlandscape/results/ising_small_iqp_fbm/iqp/local_minima.npz' # 예시 경로

if not os.path.exists(file_path):
    print(f"오류: 파일을 찾을 수 없습니다: {file_path}")
else:
    # 1. 파일 로드
    data = np.load(file_path)
    
    print(f"--- 파일 분석: {os.path.basename(file_path)} ---")
    print(f"데이터 타입: {type(data)}\n")

    # 2. .npz 파일 안에 들어있는 변수 이름(Key) 목록 확인
    # .files 속성을 통해 내부에 저장된 배열들의 이름을 알 수 있습니다.
    keys = data.files
    print(f"저장된 변수 목록 (Keys): {keys}")
    print("-" * 30)

    # 3. 각 변수별로 데이터 꺼내서 확인하기
    for key in keys:
        array_data = data[key] # 딕셔너리처럼 키를 이용해 배열을 꺼냅니다.
        print(f"변수명: '{key}'")
        print(f"  - 타입: {type(array_data)}")
        print(f"  - 형태(Shape): {array_data.shape}")
        
        # 데이터가 너무 크지 않으면 내용의 일부를 출력
        if array_data.size < 10:
            print(f"  - 값: {array_data}")
        else:
            # 큰 데이터는 앞부분 일부와 통계만 출력
            flat_data = array_data.flatten()
            print(f"  - 값(일부): {flat_data[:5]} ...")
            print(f"  - 평균: {np.mean(array_data):.4f}, 최소: {np.min(array_data):.4f}, 최대: {np.max(array_data):.4f}")
        print("-" * 30)

    # 4. 메모리 해제 (선택사항, 대용량 파일일 경우 권장)
    data.close()