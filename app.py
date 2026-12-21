import threading
import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import replace

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from physics import Params, solve_full, sweep_rod_curve


# ---------------------------------------------------------------------------
# Базовые физические параметры. Nz меняется из интерфейса.
# ---------------------------------------------------------------------------
P_BASE = Params(
    H=100.0,          # высота активной зоны, см
    R=50.0,           # радиус активной зоны, см
    Nz=60,            # базовое число узлов по высоте
    D=0.5,            # коэффициент диффузии, см
    Sigma_a=0.01,     # макросечение поглощения, 1/см
    nuSigma_f=0.02,   # nu * Sigma_f, 1/см
    Sigma_rod=0.15,   # добавка поглощения в зоне стержня, 1/см
)


def adapt_result(res: dict) -> dict:
    """Преобразует результат physics.solve_full в словарь для интерфейса."""
    k_eff = float(res["k_eff"])

    k_history = res.get("history_k", np.array([k_eff]))
    if isinstance(k_history, np.ndarray):
        k_history = k_history.tolist()

    power_profile = res.get("q", res.get("phi", np.zeros_like(res["z"])))
    if isinstance(power_profile, np.ndarray):
        power_profile = power_profile.tolist()

    balance = res.get("balance", {})
    rod_fraction = float(balance.get("rod_fraction", 0.0))
    leaked_frac = (
        float(balance.get("radial_leak", 0.0))
        + float(balance.get("axial_leak", 0.0))
    ) / max(float(balance.get("birth", 1.0)), 1e-12)

    return {
        "k_eff": k_eff,
        "k_history": k_history,
        "power_profile": power_profile,
        "absorbed_rods_pct": rod_fraction * 100.0,
        "leaked_pct": leaked_frac * 100.0,
        "T_max": float(res.get("T_max", 0.0)),
    }


def run_simulation(rod_percent: float, p: Params) -> dict:
    """Запускает расчёт для заданной глубины погружения стержней (%)."""
    h_in = p.H * rod_percent / 100.0
    res = solve_full(p, h_in)
    return adapt_result(res)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class ReactorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Модель ядерного реактора — 1D")
        self.root.geometry("1250x900")

        self._busy = False
        self._sweep_nz = None

        # Левая панель управления
        left = ttk.Frame(root, width=320)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        ttk.Label(left, text="Глубина погружения стержней, %").pack(anchor="w")
        self.rod_var = tk.DoubleVar(value=0.0)
        self.rod_slider = ttk.Scale(
            left, from_=0, to=100, orient=tk.HORIZONTAL,
            variable=self.rod_var, command=self._on_slider
        )
        self.rod_slider.pack(fill=tk.X, pady=(0, 10))

        self.rod_label = ttk.Label(left, text="0.0 %")
        self.rod_label.pack(anchor="w")

        ttk.Label(left, text="Число узлов сетки по высоте Nz").pack(anchor="w", pady=(10, 0))
        self.nz_var = tk.IntVar(value=P_BASE.Nz)
        ttk.Combobox(
            left, textvariable=self.nz_var,
            values=(20, 40, 60, 80, 100, 150, 200), state="readonly"
        ).pack(fill=tk.X)

        self.run_btn = ttk.Button(left, text="Запустить симуляцию", command=self._run)
        self.run_btn.pack(fill=tk.X, pady=(15, 5))

        self.sweep_btn = ttk.Button(left, text="Снять характеристику стержней", command=self._sweep)
        self.sweep_btn.pack(fill=tk.X, pady=(0, 15))

        self.k_label = ttk.Label(left, text="k_eff: —", font=("Arial", 12, "bold"))
        self.k_label.pack(anchor="w")

        self.status_label = ttk.Label(left, text="Статус: —")
        self.status_label.pack(anchor="w", pady=(5, 0))

        self.rod_abs_label = ttk.Label(left, text="Поглощено стержнями: —")
        self.rod_abs_label.pack(anchor="w")

        self.leak_label = ttk.Label(left, text="Утечка: —")
        self.leak_label.pack(anchor="w")

        self.tmax_label = ttk.Label(left, text="T_max: —")
        self.tmax_label.pack(anchor="w")

        # Правая панель с графиками
        right = ttk.Frame(root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.fig = Figure(figsize=(9, 8), dpi=100)
        self.ax1 = self.fig.add_subplot(311)
        self.ax2 = self.fig.add_subplot(312)
        self.ax3 = self.fig.add_subplot(313)

        # Даём место между графиками, чтобы заголовки и подписи не налезали
        self.fig.subplots_adjust(left=0.11, right=0.97, top=0.94, bottom=0.08, hspace=0.8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._setup_ax1()
        self._setup_ax2()
        self._setup_ax3()
        self._clear_ax3_hint(draw=False)
        self.canvas.draw()

    # ------------------------------------------------------------------
    # Оформление осей
    # ------------------------------------------------------------------
    def _setup_ax1(self):
        self.ax1.set_title("Сходимость k_eff", pad=8)
        self.ax1.set_xlabel("Итерация степенного метода")
        self.ax1.set_ylabel("k_eff")
        self.ax1.grid(True)

    def _setup_ax2(self):
        self.ax2.set_title("Профиль энерговыделения q(z)", pad=8)
        self.ax2.set_xlabel("z, см")
        self.ax2.set_ylabel("q / q_max")
        self.ax2.grid(True)
        self.ax2.set_xlim(0, P_BASE.H)

    def _setup_ax3(self):
        self.ax3.set_title("Характеристика стержней", pad=8)
        self.ax3.set_xlabel("Погружение стержней, %")
        self.ax3.set_ylabel("k_eff")
        self.ax3.grid(True)

    def _clear_ax3_hint(self, draw=True):
        self.ax3.clear()
        self._setup_ax3()
        self.ax3.set_xlim(0, 100)
        self.ax3.set_ylim(0, 2.0)
        self.ax3.text(
            50, 1.0, "Нажмите «Снять характеристику стержней»",
            ha="center", va="center", fontsize=9, color="gray"
        )
        if draw:
            self.canvas.draw()

    def _on_slider(self, _value):
        self.rod_label.config(text=f"{self.rod_var.get():.1f} %")

    def _set_busy(self, busy: bool):
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.run_btn.config(state=state)
        self.sweep_btn.config(state=state)

    # ------------------------------------------------------------------
    # Запуск расчёта
    # ------------------------------------------------------------------
    def _run(self):
        if self._busy:
            return
        rod_percent = float(self.rod_var.get())
        nz = int(self.nz_var.get())

        # Если Nz изменился, старая характеристика стержней уже неактуальна
        if self._sweep_nz is not None and self._sweep_nz != nz:
            self._clear_ax3_hint()

        self._set_busy(True)
        threading.Thread(
            target=self._run_worker, args=(rod_percent, nz), daemon=True
        ).start()

    def _run_worker(self, rod_percent: float, nz: int):
        try:
            p = replace(P_BASE, Nz=nz)
            data = run_simulation(rod_percent, p)
            self.root.after(0, self._update_plots, data)
        except Exception as exc:
            self.root.after(0, messagebox.showerror, "Ошибка расчёта", str(exc))
        finally:
            self.root.after(0, self._set_busy, False)

    def _update_plots(self, data: dict):
        # Обновляем только первые два графика; третий не стираем
        self.ax1.clear()
        self.ax2.clear()
        self._setup_ax1()
        self._setup_ax2()

        k_hist = np.asarray(data.get("k_history", []), dtype=float)
        if k_hist.size:
            self.ax1.plot(np.arange(1, k_hist.size + 1), k_hist, "b-")
            self.ax1.axhline(1.0, color="r", linestyle="--", linewidth=0.8)

        q = np.asarray(data.get("power_profile", []), dtype=float)
        if q.size:
            q_max = float(q.max())
            q_disp = q / q_max if q_max > 0 else q
            z = np.linspace(0.0, P_BASE.H, q.size)
            self.ax2.plot(z, q_disp, "g-")

        k = data.get("k_eff", float("nan"))
        self.k_label.config(text=f"k_eff: {k:.4f}")

        if k > 1.001:
            status, color = "Разгон (надкритичен)", "red"
        elif k < 0.999:
            status, color = "Затухание (подкритичен)", "blue"
        else:
            status, color = "Стабилен (критичен)", "green"
        self.status_label.config(text=f"Статус: {status}", foreground=color)

        self.rod_abs_label.config(
            text=f"Поглощено стержнями: {data.get('absorbed_rods_pct', 0):.1f} %"
        )
        self.leak_label.config(text=f"Утечка: {data.get('leaked_pct', 0):.1f} %")
        self.tmax_label.config(text=f"T_max: {data.get('T_max', 0):.1f} K")

        self.canvas.draw()

    # ------------------------------------------------------------------
    # Серия по стержням
    # ------------------------------------------------------------------
    def _sweep(self):
        if self._busy:
            return
        nz = int(self.nz_var.get())
        self._set_busy(True)
        threading.Thread(
            target=self._sweep_worker, args=(nz,), daemon=True
        ).start()

    def _sweep_worker(self, nz: int):
        try:
            p = replace(P_BASE, Nz=nz)
            h_list, k_list = sweep_rod_curve(p, step=10.0)
            self.root.after(0, self._update_sweep_plot, h_list, k_list, nz)
        except Exception as exc:
            self.root.after(0, messagebox.showerror, "Ошибка расчёта", str(exc))
        finally:
            self.root.after(0, self._set_busy, False)

    def _update_sweep_plot(self, h_list, k_list, nz: int):
        self._sweep_nz = nz
        self.ax3.clear()
        self._setup_ax3()
        self.ax3.plot(h_list, k_list, "o-")
        self.ax3.axhline(1.0, color="r", linestyle="--", linewidth=0.8)
        self.ax3.set_xlim(0, 100)
        ymax = max(1.2, float(np.max(k_list)) * 1.1) if len(k_list) else 2.0
        self.ax3.set_ylim(0, ymax)
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = ReactorApp(root)
    root.mainloop()
