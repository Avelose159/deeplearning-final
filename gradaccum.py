"""8장씩 기울기를 누적해 32장 배치 학습을 재현하는 실험 (A·B·C + 4장 조건).

실행:
    python gradaccum.py            # A·B·C 5에포크 + 4장 실험
    python gradaccum.py --only4    # 4장 실험만 (첫 32장)
    python gradaccum.py --only4 --wrong   # 손실 나누기를 일부러 뺀 경우
"""
import argparse
import copy

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 0
BATCH = 32   # 갱신 한 번이 대표하는 사진 수
EPOCHS = 5
LR = 0.1


def load_data():
    x, y = load_digits(return_X_y=True)  # x: (1797, 64), 이미 펼쳐진 벡터
    x = x / 16.0
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=1280, stratify=y, random_state=42
    )
    # 분할 뒤 순서를 고정한다(셔플 없음). A·B·C가 같은 샘플을 같은 순서로 본다.
    return (
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(x_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )


def make_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def train(init_state, x, y, micro, accum_n, epochs, divide=True):
    """micro장씩 읽고 accum_n묶음마다 한 번 갱신한다.

    반환: (모델, 첫 32장 처리 직후의 첫 층 W, optimizer.step() 실행 횟수)
    """
    model = make_model()
    model.load_state_dict(copy.deepcopy(init_state))  # 항상 같은 초기 가중치
    loss_fn = nn.CrossEntropyLoss()                   # 묶음 평균 손실
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)

    steps = 0
    seen = 0
    first_w = None
    optimizer.zero_grad()
    for _ in range(epochs):
        for i, start in enumerate(range(0, len(x), micro)):
            xb, yb = x[start:start + micro], y[start:start + micro]
            loss = loss_fn(model(xb), yb)
            if accum_n > 1 and divide:
                loss = loss / accum_n     # 묶음 크기가 같으므로 1/accum_n 비중
            loss.backward()               # 기울기는 .grad에 더해진다
            if (i + 1) % accum_n == 0:
                optimizer.step()          # 모은 기울기로 한 번 갱신
                optimizer.zero_grad()     # 갱신 뒤에 지운다
                steps += 1
            seen += len(xb)
            if first_w is None and seen >= BATCH:
                first_w = model[0].weight.detach().clone()
    return model, first_w, steps


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    return int((model(x).argmax(dim=1) == y).sum())


def max_diff(a, b):
    return (a - b).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only4", action="store_true", help="4장 실험만 실행")
    parser.add_argument("--wrong", action="store_true",
                        help="4장 실험에서 손실 나누기를 뺀다")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    x_train, y_train, x_test, y_test = load_data()
    init_state = copy.deepcopy(make_model().state_dict())  # 저장해 둔 초기 가중치

    first_x, first_y = x_train[:BATCH], y_train[:BATCH]

    if not args.only4:
        configs = {
            "A": dict(micro=32, accum_n=1),
            "B": dict(micro=8, accum_n=1),
            "C": dict(micro=8, accum_n=4),
        }
        results = {
            name: train(init_state, x_train, y_train, epochs=EPOCHS, **cfg)
            for name, cfg in configs.items()
        }
        model_a, w_a, _ = results["A"]

        print(f"train={len(x_train)}  test={len(x_test)}  epochs={EPOCHS}")
        print(f"{'방법':<4}{'첫 32장 후 최대 차이':>18}{'갱신 횟수':>10}"
              f"{'정답/517':>10}{'정확도':>9}")
        for name, (model, first_w, steps) in results.items():
            correct = evaluate(model, x_test, y_test)
            print(f"{name:<6}{max_diff(w_a, first_w):>18.3e}{steps:>12}"
                  f"{correct:>12}{correct / len(x_test):>11.2%}")
        for name in ("B", "C"):
            d = max_diff(model_a[0].weight, results[name][0][0].weight)
            print(f"5에포크 후 첫 층 W의 A 대비 최대 차이 ({name}): {d:.3e}")
        print()

    # 4장 조건: 처음 32장만, 8묶음을 모아 한 번 갱신
    _, w_a32, _ = train(init_state, first_x, first_y, micro=32, accum_n=1, epochs=1)
    _, w_4, steps = train(init_state, first_x, first_y, micro=4, accum_n=8,
                          epochs=1, divide=not args.wrong)
    label = "손실 나누기 없음" if args.wrong else "손실 / 8"
    print(f"[4장 x 8묶음, {label}] 갱신 횟수: {steps}, "
          f"A 대비 최대 W 차이: {max_diff(w_a32, w_4):.3e}")


if __name__ == "__main__":
    main()
