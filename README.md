# 딥러닝: 8장씩 기울기 누적으로 32장 배치 학습 재현

필요한 패키지: Python 3.10 이상, `torch`, `scikit-learn`, `numpy`

```bash
pip install torch scikit-learn numpy
python gradaccum.py                 # A·B·C 실험 + 4장 실험
python gradaccum.py --only4         # 4장 실험만
python gradaccum.py --only4 --wrong # 손실 나누기를 뺀 경우
```

| 방법 | 읽는 단위 | 갱신 시점 |
|---|---|---|
| A (기준) | 32장 | 32장마다 |
| B (작은 배치) | 8장 | 8장마다 |
| C (기울기 누적) | 8장 | 네 묶음(32장)마다, 손실은 4로 나눔 |
| 4장 조건 | 4장 | 여덟 묶음(32장)마다, 손실은 8로 나눔 |

