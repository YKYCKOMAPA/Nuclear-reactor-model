#физ-мат модель, расчеты 
"""
physics.py — детерминированная 1D-модель активной зоны.

Нейтроника (диффузионное приближение, 1D по высоте z):
    -D * Phi'' + (Sigma_a + Sigma_r + Sigma_rod(z, h_in)) * Phi
        = (1/k) * nuSigma_f * Phi,      z in [0, H]
    Phi(0) = Phi(H) = 0.
    Sigma_r = D * B_r^2,  B_r^2 = (2.405 / R)^2.

Тепло (1D по z, эффективная модель):
    -d/dz (lambda_eff * dT/dz) + h_conv * (T - T_cool) = q(z),
    q(z) = E_f * Sigma_f * Phi(z).
    ГУ: T(0) = T(H) = T_cool (Дирихле, упрощённо).

Сечения — эффективные одногрупповые константы (не зависят от E, T, z,
кроме зоны стержня). Обратная связь Sigma(T) заморожена.

Модуль не имеет побочных эффектов при импорте.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------------------------------------------------------------------------
# Параметры
# ---------------------------------------------------------------------------

@dataclass
class Params:
    # Геометрия
    H: float            # высота зоны, см
    R: float            # радиус зоны, см (радиальная утечка)
    Nz: int             # число узлов сетки по z (>= 3)

    # Нейтронные константы (эффективные одногрупповые)
    D: float            # коэффициент диффузии, см
    Sigma_a: float      # макросечение поглощения, 1/см
    nuSigma_f: float    # nu * Sigma_f, 1/см

    # Стержни
    Sigma_rod: float    # добавка поглощения в зоне стержня, 1/см

    # Тепловые константы (эффективные)
    E_f: float = 3.2e-11        # энергия на деление, Дж (200 МэВ)
    lambda_eff: float = 0.5     # эффективная теплопроводность вдоль z, Вт/(м·К)
    h_conv: float = 1.0e4       # эффективный теплоотвод на ед. длины, Вт/(м·К)
    T_cool: float = 300.0       # температура теплоносителя, К

    # Численные параметры
    tol: float = 1e-8
    max_iter: int = 2000

    def __post_init__(self) -> None:
        if self.Nz < 3:
            raise ValueError("Nz должно быть >= 3")
        if self.H <= 0 or self.R <= 0:
            raise ValueError("H и R должны быть > 0")
        if self.D <= 0:
            raise ValueError("D должно быть > 0")
        if self.Sigma_a <= 0:
            raise ValueError("Sigma_a должно быть > 0")
        if self.nuSigma_f <= 0:
            raise ValueError("nuSigma_f должно быть > 0")
        if self.Sigma_rod < 0:
            raise ValueError("Sigma_rod должно быть >= 0")
        if self.lambda_eff <= 0:
            raise ValueError("lambda_eff должно быть > 0")


# ---------------------------------------------------------------------------
# Вспомогательные величины
# ---------------------------------------------------------------------------

def radial_buckling(p: Params) -> float:
    """B_r^2 = (2.405 / R)^2 — радиальный геометрический параметр."""
    return (2.405 / p.R) ** 2


def sigma_r(p: Params) -> float:
    """Эффективное псевдопоглощение за счёт радиальной утечки."""
    return p.D * radial_buckling(p)


def rod_profile(z: np.ndarray, p: Params, h_in: float) -> np.ndarray:
    """Sigma_rod(z, h_in): константа p.Sigma_rod в зоне z in [H - h_in, H]."""
    if h_in <= 0.0:
        return np.zeros_like(z)
    if h_in >= p.H:
        return np.full_like(z, p.Sigma_rod)
    z_start = p.H - h_in
    return np.where(z >= z_start, p.Sigma_rod, 0.0)


# ---------------------------------------------------------------------------
# Дискретизация нейтронной задачи: матрицы A (потери) и F (рождение)
# ---------------------------------------------------------------------------

def build_operators(p: Params, h_in: float):
    """
    Возвращает (A, F) — разреженные матрицы для задачи F phi = k A phi.

    Конечно-разностная аппроксимация на равномерной сетке h = H/(Nz-1):
        -D (phi_{i+1} - 2 phi_i + phi_{i-1}) / h^2
            + sigma_i phi_i = (1/k) f_i phi_i
    Граничные условия phi_0 = phi_{Nz-1} = 0 (узлы 0 и Nz-1 исключены).
    """
    N = p.Nz
    h = p.H / (N - 1)
    z = np.linspace(0.0, p.H, N)

    sigma = p.Sigma_a + sigma_r(p) + rod_profile(z, p, h_in)
    f = np.full(N, p.nuSigma_f)

    n = N - 2
    main = (2.0 * p.D / h**2) + sigma[1:-1]
    off = -p.D / h**2 * np.ones(n - 1)

    A = sp.diags(
        diagonals=[off, main, off],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    F = sp.diags(f[1:-1], offsets=0, shape=(n, n), format="csr")
    return A, F


# ---------------------------------------------------------------------------
# Степенной метод
# ---------------------------------------------------------------------------

def power_iteration(A, F, phi0: Optional[np.ndarray] = None,
                    tol: float = 1e-8, max_iter: int = 2000):
    """
    Степенной метод для задачи F phi = k A phi.

    Итерация:
        s = F phi^(n)
        k^(n) = <s, phi^(n)> / <A phi^(n), phi^(n)>   (отношение Рэлея)
        phi^(n+1) = A^{-1} s, нормировка ||phi||_2 = 1

    Возвращает (k_eff, phi, history_k, history_res).
    """
    n = A.shape[0]
    phi = np.ones(n) if phi0 is None else np.asarray(phi0, dtype=float).copy()
    phi /= np.linalg.norm(phi)

    history_k = []
    history_res = []

    k_old = None
    for it in range(max_iter):
        Aphi = A @ phi
        Fphi = F @ phi

        denom = float(phi @ Aphi)
        numer = float(phi @ Fphi)
        k = numer / denom

        s = Fphi
        y = spla.spsolve(A, s)
        y_norm = np.linalg.norm(y)
        phi_new = y / y_norm

        res = np.linalg.norm(F @ phi_new - k * (A @ phi_new))

        history_k.append(k)
        history_res.append(res)

        if k_old is not None and abs(k - k_old) < tol and res < tol:
            phi = phi_new
            break

        k_old = k
        phi = phi_new

    return k, phi, np.array(history_k), np.array(history_res)


# ---------------------------------------------------------------------------
# Полный расчёт нейтроники для заданной глубины
# ---------------------------------------------------------------------------

def solve_neutronics(p: Params, h_in: float):
    """
    Полный расчёт нейтроники для глубины h_in.

    Возвращает dict:
        k_eff, phi (нормированный на максимум = 1), z (полная сетка),
        q (профиль энерговыделения), balance (доли), rod_fraction,
        power_rel, history_k, history_res.
    """
    A, F = build_operators(p, h_in)
    k_eff, phi_inner, hist_k, hist_res = power_iteration(
        A, F, tol=p.tol, max_iter=p.max_iter
    )

    # Восстанавливаем полный вектор с граничными нулями
    N = p.Nz
    z = np.linspace(0.0, p.H, N)
    phi = np.zeros(N)
    phi[1:-1] = phi_inner

    # Нормировка на максимум = 1 (для профиля)
    phi_max = phi.max()
    phi_norm = phi / phi_max if phi_max > 0 else phi

    # Энерговыделение q(z) = E_f * Sigma_f * Phi
    # Sigma_f = nuSigma_f / nu; nu ~ 2.43 (U-235), но для относительного
    # профиля достаточно q ~ Phi. Для мощности используем E_f*Sigma_f.
    # Здесь считаем Sigma_f = nuSigma_f / 2.43 (эффективное nu).
    nu_eff = 2.43
    Sigma_f = p.nuSigma_f / nu_eff
    q = p.E_f * Sigma_f * phi

    # Баланс нейтронов (взвешенный по Phi^2, как в слабой форме)
    # Интегрируем по сетке (трапеции)
    sigma = p.Sigma_a + sigma_r(p) + rod_profile(z, p, h_in)
    # Утечка на торцах: -D dPhi/dz|_0 + D dPhi/dz|_H
    # Аппроксимация односторонней разностью:
    h = p.H / (N - 1)
    leak_bottom = p.D * (phi[1] - phi[0]) / h   # -D dPhi/dz|_0 ~ -D*(phi[1]-phi[0])/h
    leak_top = p.D * (phi[-1] - phi[-2]) / h    # +D dPhi/dz|_H ~ D*(phi[-1]-phi[-2])/h
    leak_z = leak_bottom + leak_top

    birth = np.trapezoid(p.nuSigma_f * phi, z)
    absorb = np.trapezoid(p.Sigma_a * phi, z)
    rod_abs = np.trapezoid(rod_profile(z, p, h_in) * phi, z)
    radial_leak = np.trapezoid(sigma_r(p) * phi, z)

    total_losses = absorb + rod_abs + radial_leak + leak_z
    rod_fraction = rod_abs / birth if birth > 0 else 0.0

    balance = {
        "birth": birth,
        "absorb": absorb,
        "rod": rod_abs,
        "radial_leak": radial_leak,
        "axial_leak": leak_z,
        "total_losses": total_losses,
        "rod_fraction": rod_fraction,
    }

    return {
        "k_eff": k_eff,
        "phi": phi_norm,
        "phi_raw": phi,
        "z": z,
        "q": q,
        "balance": balance,
        "rod_fraction": rod_fraction,
        "power_rel": None,  # заполняется в solve_full
        "history_k": hist_k,
        "history_res": hist_res,
    }


# ---------------------------------------------------------------------------
# Тепловая задача (1D по z, Дирихле на торцах)
# ---------------------------------------------------------------------------

def solve_thermal(p: Params, z: np.ndarray, q: np.ndarray):
    """
    Решает -lambda_eff T'' + h_conv (T - T_cool) = q(z), T(0)=T(H)=T_cool.

    Возвращает T(z) на той же сетке.
    """
    N = len(z)
    h = p.H / (N - 1)

    # Внутренние узлы: i = 1..N-2
    n = N - 2
    main = (2.0 * p.lambda_eff / h**2) + p.h_conv
    off = -p.lambda_eff / h**2 * np.ones(n - 1)
    A_th = sp.diags(
        diagonals=[off, main, off],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    rhs = q[1:-1] + p.h_conv * p.T_cool

    T_inner = spla.spsolve(A_th, rhs)

    T = np.full(N, p.T_cool)
    T[1:-1] = T_inner
    return T


# ---------------------------------------------------------------------------
# Полный связанный расчёт (нейтроника + тепло, без обратной связи)
# ---------------------------------------------------------------------------

def solve_full(p: Params, h_in: float):
    """
    Полный расчёт: нейтроника -> источник -> тепло.
    Обратная связь Sigma(T) заморожена (не моделируется).
    """
    res = solve_neutronics(p, h_in)
    T = solve_thermal(p, res["z"], res["q"])
    res["T"] = T
    res["T_max"] = float(T.max())
    res["T_avg"] = float(np.trapezoid(T, res["z"]) / p.H)
    return res


# ---------------------------------------------------------------------------
# Серия по глубине стержней
# ---------------------------------------------------------------------------

def sweep_rod_curve(p: Params, step: float = 10.0, progress_cb=None):
    """
    Серия расчётов по h_in от 0 до 100% с шагом step (в процентах).
    Возвращает (h_list, k_list).
    progress_cb(i, n) — колбэк прогресса для UI.
    """
    hs = np.arange(0.0, 100.0 + 1e-9, step)
    n = len(hs)
    h_list, k_list = [], []
    for i, hpct in enumerate(hs):
        h_in = p.H * hpct / 100.0
        res = solve_neutronics(p, h_in)
        h_list.append(hpct)
        k_list.append(res["k_eff"])
        if progress_cb is not None:
            progress_cb(i, n)
    return np.array(h_list), np.array(k_list)