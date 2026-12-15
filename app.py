import numpy as np

# Временная заглушка (потом замените на: from physics import simulate_reactor)
def simulate_reactor(rod_percent: float, n_neutrons: int = 5000, n_generations: int = 50) -> dict:
    # Имитируем падение k_eff при опускании стержней
    base_k = 1.2 - 0.4 * (rod_percent / 100.0)
    k_history = base_k + np.random.normal(0, 0.015, size=n_generations)
    
    # Имитируем профиль тепла по высоте (срез сверху от стержней)
    z = np.linspace(0, 100, 30)
    power_profile = np.sin(np.pi * z / 100) * (1 - (z / 100) * (rod_percent / 100.0))
    
    return {
        "k_eff": float(np.mean(k_history[-20:])),
        "k_history": k_history.tolist(),
        "power_profile": np.maximum(0, power_profile).tolist(),
        "absorbed_rods_pct": round(rod_percent * 0.45, 1),
        "leaked_pct": 12.5
    }

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Создаем фигуру с двумя графиками друг под другом (или рядом)
fig = Figure(figsize=(8, 6), dpi=100)
ax1 = fig.add_subplot(211) # Верхний график: сходимость k_eff
ax2 = fig.add_subplot(212) # Нижний график: профиль энерговыделения

canvas = FigureCanvasTkAgg(fig, master=right_frame)
canvas.get_tk_widget().pack(fill="both", expand=True)
