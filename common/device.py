"""GPU 설정 (Lab 4 S4)

  # [변경] 패키지 구조 때문에 형태를 바꾼 곳 (동작은 같음)
"""
import torch

# GPU가 있으면 "cuda", 없으면 "cpu"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    """난수 시드 고정. 같은 코드를 다시 돌려도 같은 결과가 나오게 한다."""
    torch.manual_seed(seed)


def print_device():
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


# [변경] 원본은 노트북 첫 셀에서 바로 실행. 여기서는 import 될 때 한 번 실행된다.
print_device()
set_seed(42)
