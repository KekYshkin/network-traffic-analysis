"""
Тема 4. Поле сетевого трафика: дивергенция и ротор.
Генерация данных (один скрипт на команду) + проверка.

Выход: traffic_field_noisy.csv (шум 5%), traffic_field_true.csv (истинное поле).
Проверка: div F = 2, rot F = 2 (численные разности по внутренней области).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # фикс. seed — воспроизводимость

# --- 1. Сетка 20x20 на D = [-2, 2]^2 ---
n = 20
xs = np.linspace(-2, 2, n)
ys = np.linspace(-2, 2, n)
X, Y = np.meshgrid(xs, ys)

# --- 2. Поле F(x,y) = (x - y, x + y) ---
Fx_true, Fy_true = X - Y, X + Y

# --- 3. Шум 5% ---
amp_x, amp_y = np.abs(Fx_true).mean(), np.abs(Fy_true).mean()
Fx_noisy = Fx_true + rng.normal(0, 0.05 * amp_x, X.shape)
Fy_noisy = Fy_true + rng.normal(0, 0.05 * amp_y, X.shape)

# --- 4. Сохранение ---
pd.DataFrame({"x": X.ravel(), "y": Y.ravel(),
              "F_x": Fx_noisy.ravel(), "F_y": Fy_noisy.ravel()}
             ).to_csv("traffic_field_noisy.csv", index=False)
pd.DataFrame({"x": X.ravel(), "y": Y.ravel(),
              "F_x": Fx_true.ravel(), "F_y": Fy_true.ravel()}
             ).to_csv("traffic_field_true.csv", index=False)

# --- 5. Проверка: div F = 2, rot F = 2 ---
def div_rot(Fx, Fy, xs, ys):
    hx, hy = xs[1] - xs[0], ys[1] - ys[0]
    return (np.gradient(Fx, hx, axis=1) + np.gradient(Fy, hy, axis=0),
            np.gradient(Fy, hx, axis=1) - np.gradient(Fx, hy, axis=0))

sl = np.s_[2:-2, 2:-2]                   # внутренняя область, без краёв
for name, (Fx, Fy) in [("истинное", (Fx_true, Fy_true)),
                       ("зашумлённое 5%", (Fx_noisy, Fy_noisy))]:
    div, rot = div_rot(Fx, Fy, xs, ys)
    print(f"{name:16s}: div F = {div[sl].mean():.4f} ± {div[sl].std():.4f}   "
          f"rot F = {rot[sl].mean():.4f} ± {rot[sl].std():.4f}   (теория: 2 и 2)")
