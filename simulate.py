"""모아레 무늬로 구조물의 미세 변형률을 추정하는 간단한 계산 모델 (합성 영상)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)
P_REF, P_OBJ = 1.00, 1.05                  # 기준 격자와 부착 격자의 간격 (mm)
x = np.arange(0, 400, 0.05)                # 길이 400 mm
LIMIT = 2000e-6                            # 경고 기준 변형률


def capture(strain):
    ref = 0.5 + 0.5 * np.cos(2 * np.pi * x / P_REF)
    obj = 0.5 + 0.5 * np.cos(2 * np.pi * x / (P_OBJ * (1 + strain)))
    return ref * obj + rng.normal(0, 0.02, x.size)


def moire_freq(signal):
    """저주파 영역의 최대 FFT 봉우리(모아레 주파수, 1/mm)를 보간해 찾는다."""
    n = 1 << 19
    spec = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(x.size), n))
    f = np.fft.rfftfreq(n, 0.05)
    band = np.where((f > 0.01) & (f < 0.2))[0]
    i = band[spec[band].argmax()]
    a, b, c = np.log(spec[i - 1:i + 2])
    return f[i] + 0.5 * (a - c) / (a - 2 * b + c) * f[1]


def estimate(signal):
    p = 1 / (1 / P_REF - moire_freq(signal))   # 변형된 격자 간격
    return p / P_OBJ - 1


true = np.linspace(0, 3000e-6, 31)             # 시간에 따라 커지는 변형
est = np.array([estimate(capture(s)) for s in true])
alarm = next((i for i, e in enumerate(est) if e > LIMIT), None)

out = Path("results")
out.mkdir(exist_ok=True)
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "value"])
    w.writerow(["strain_rmse_microstrain", f"{np.sqrt(np.mean((est - true) ** 2)) * 1e6:.1f}"])
    w.writerow(["first_alarm_step", "none" if alarm is None else alarm])
    w.writerow(["true_strain_at_alarm_microstrain", "none" if alarm is None else f"{true[alarm] * 1e6:.0f}"])
    w.writerow(["moire_period_before_mm", f"{1 / moire_freq(capture(0)):.2f}"])
    w.writerow(["moire_period_after_mm", f"{1 / moire_freq(capture(true[-1])):.2f}"])

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
kernel = np.ones(40) / 40                      # 격자 한 주기(2 mm) 평균 = 카메라 흐림
for s, label in [(0, "no strain"), (true[-1], "3000 microstrain")]:
    axes[0].plot(x[:4000], np.convolve(capture(s), kernel, "same")[:4000], label=label)
axes[0].set(xlabel="position (mm)", ylabel="moire intensity")
axes[1].plot(true * 1e6, est * 1e6, "o", label="estimate")
axes[1].plot(true * 1e6, true * 1e6, "k", label="true")
axes[1].axhline(LIMIT * 1e6, color="r", ls="--", label="limit")
axes[1].set(xlabel="true strain (microstrain)", ylabel="estimated")
for a in axes:
    a.legend()
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=150)
print((out / "summary.csv").read_text())
