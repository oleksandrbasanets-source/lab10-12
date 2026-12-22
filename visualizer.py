"""Модуль для візуалізації результатів чисельного аналізу за допомогою Matplotlib."""

import matplotlib.pyplot as plt
import numpy as np


class ResultVisualizer:
    """Клас для побудови та збереження графіків інтерполяції, апроксимації, інтегрування та ОДР."""

    def __init__(self, dpi: int = 150):
        self._dpi = dpi
        plt.rcParams["font.family"] = "DejaVu Sans"

    def plot_interpolation_and_approximation(
        self,
        x_exp: np.ndarray,
        y_exp: np.ndarray,
        interp_res: dict,
        approx_res: dict,
        filename: str = "plot_interp_approx.png",
        show: bool = False,
    ) -> str:
        """Будує графік експериментальних точок, інтерполяції та апроксимації."""
        plt.figure(figsize=(10, 5.5))
        plt.scatter(x_exp, y_exp, color="crimson", s=45, zorder=5, label="Експериментальні дані")
        plt.plot(
            interp_res["x_dense"],
            interp_res["y_dense"],
            linestyle="--",
            linewidth=1.8,
            color="darkorange",
            label=f"Інтерполяція ({interp_res['method']})",
        )
        plt.plot(
            approx_res["x_dense"],
            approx_res["y_dense"],
            linestyle="-",
            linewidth=2.3,
            color="royalblue",
            label=f"Апроксимація curve_fit (R² = {approx_res['r2']:.4f})",
        )
        plt.title("Інтерполяція та нелінійна апроксимація експериментальних даних", fontsize=12, fontweight="bold")
        plt.xlabel("Час t, с", fontsize=10)
        plt.ylabel("Амплітуда сигналу y(t)", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(filename, dpi=self._dpi)
        if show:
            plt.show()
        plt.close()
        return filename

    def plot_integration(
        self,
        approx_res: dict,
        integ_res: dict,
        filename: str = "plot_integration.png",
        show: bool = False,
    ) -> str:
        """Будує графік підінтегральної функції із заштрихованою областю інтегрування [a, b]."""
        x_dense = approx_res["x_dense"]
        y_dense = approx_res["y_dense"]
        a, b = integ_res["a"], integ_res["b"]

        plt.figure(figsize=(10, 5.5))
        plt.plot(x_dense, y_dense, color="navy", linewidth=2.2, label="Апроксимуюча функція f(t)")

        mask = (x_dense >= a) & (x_dense <= b)
        plt.fill_between(
            x_dense[mask],
            0,
            y_dense[mask],
            color="skyblue",
            alpha=0.5,
            label=f"Площа на [{a:.1f}; {b:.1f}]: I = {integ_res['quad_value']:.4f}",
        )
        plt.axhline(0, color="black", linewidth=0.9)
        plt.axvline(a, color="gray", linestyle=":", linewidth=1.2)
        plt.axvline(b, color="gray", linestyle=":", linewidth=1.2)

        plt.title(f"Чисельне інтегрування функції на відрізку [{a:.1f}; {b:.1f}]", fontsize=12, fontweight="bold")
        plt.xlabel("Час t, с", fontsize=10)
        plt.ylabel("f(t)", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(filename, dpi=self._dpi)
        if show:
            plt.show()
        plt.close()
        return filename

    def plot_ode_solution(
        self,
        ode_res: dict,
        filename: str = "plot_ode.png",
        show: bool = False,
    ) -> str:
        """Будує графік чисельного розв'язку звичайного диференціального рівняння."""
        plt.figure(figsize=(10, 5.5))
        plt.plot(
            ode_res["t"],
            ode_res["y"],
            color="seagreen",
            linewidth=2.3,
            label=f"Розв'язок RK45 (y0={ode_res['y0']}, k={ode_res['k']})",
        )
        plt.title("Чисельний розв'язок ОДР: dy/dt = -k·y + sin(t)", fontsize=12, fontweight="bold")
        plt.xlabel("Час t, с", fontsize=10)
        plt.ylabel("y(t)", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(filename, dpi=self._dpi)
        if show:
            plt.show()
        plt.close()
        return filename
