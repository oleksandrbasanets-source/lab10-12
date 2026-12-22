"""Модуль для виконання чисельного аналізу за допомогою бібліотек SciPy та NumPy."""

import numpy as np
from scipy import integrate, interpolate, optimize


class NumericalAnalyzer:
    """Клас для інтерполяції, нелінійної апроксимації, інтегрування та розв'язання ОДР."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        if len(x) != len(y) or len(x) < 5:
            raise ValueError("Масиви x та y повинні мати однакову довжину (щонайменше 5 точок).")
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)
        self._fitted_params = None

    @staticmethod
    def damped_cosine_model(x: np.ndarray, a: float, b: float, omega: float, phi: float, c: float) -> np.ndarray:
        """Модель затухаючих гармонійних коливань: A * exp(-b * x) * cos(omega * x + phi) + c."""
        return a * np.exp(-b * x) * np.cos(omega * x + phi) + c

    def interpolate_data(self, method: str = "cubic", num_points: int = 250) -> dict:
        """Виконує лінійну або кубічну сплайн-інтерполяцію даних."""
        if method not in ("linear", "cubic"):
            raise ValueError("Метод інтерполяції має бути 'linear' або 'cubic'.")
        if num_points < 10:
            raise ValueError("Кількість точок сітки повинна бути не менше 10.")

        x_dense = np.linspace(self._x.min(), self._x.max(), num_points)
        if method == "cubic":
            spline = interpolate.CubicSpline(self._x, self._y)
            y_dense = spline(x_dense)
        else:
            lin_func = interpolate.interp1d(self._x, self._y, kind="linear")
            y_dense = lin_func(x_dense)

        return {
            "method": method,
            "x_dense": x_dense,
            "y_dense": y_dense,
        }

    def approximate_curve(self) -> dict:
        """Виконує нелінійну апроксимацію методом найменших квадратів (scipy.optimize.curve_fit)."""
        initial_guess = [4.0, 0.2, 1.5, 0.0, float(np.mean(self._y))]
        params, _ = optimize.curve_fit(
            self.damped_cosine_model,
            self._x,
            self._y,
            p0=initial_guess,
            maxfev=10000,
        )
        self._fitted_params = params

        y_pred = self.damped_cosine_model(self._x, *params)
        residuals = self._y - y_pred
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((self._y - np.mean(self._y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        x_dense = np.linspace(self._x.min(), self._x.max(), 250)
        y_dense = self.damped_cosine_model(x_dense, *params)

        return {
            "params": {
                "A": float(params[0]),
                "b": float(params[1]),
                "omega": float(params[2]),
                "phi": float(params[3]),
                "c": float(params[4]),
            },
            "r2": r2,
            "rmse": rmse,
            "x_dense": x_dense,
            "y_dense": y_dense,
        }

    def integrate_model(self, a: float, b: float) -> dict:
        """Обчислює визначений інтеграл апроксимуючої функції на [a, b] методами quad та trapezoid."""
        if a >= b:
            raise ValueError("Нижня межа інтегрування 'a' повинна бути меншою за верхню межу 'b'.")
        if self._fitted_params is None:
            self.approximate_curve()

        func = lambda t: float(self.damped_cosine_model(t, *self._fitted_params))
        quad_value, quad_error = integrate.quad(func, a, b)

        mask = (self._x >= a) & (self._x <= b)
        if np.sum(mask) >= 2:
            trapz_value = float(integrate.trapezoid(self._y[mask], self._x[mask]))
        else:
            x_grid = np.linspace(a, b, 100)
            trapz_value = float(integrate.trapezoid(self.damped_cosine_model(x_grid, *self._fitted_params), x_grid))

        return {
            "a": float(a),
            "b": float(b),
            "quad_value": float(quad_value),
            "quad_error": float(quad_error),
            "trapezoid_value": trapz_value,
            "abs_diff": abs(float(quad_value) - trapz_value),
        }

    def solve_ode(self, y0: float = 2.0, k: float = 0.5, t_end: float = 10.0) -> dict:
        """Розв'язує ОДР dy/dt = -k * y + sin(t) з початковою умовою y(0) = y0 методом RK45."""
        if t_end <= 0:
            raise ValueError("Кінцевий час t_end повинен бути додатним числом.")
        if k < 0:
            raise ValueError("Коефіцієнт затухання k не може бути від'ємним.")

        def ode_rhs(t, y):
            return -k * y + np.sin(t)

        t_eval = np.linspace(0.0, t_end, 200)
        sol = integrate.solve_ivp(ode_rhs, (0.0, t_end), [y0], t_eval=t_eval, method="RK45")

        if not sol.success:
            raise RuntimeError(f"Помилка розв'язання ОДР: {sol.message}")

        return {
            "y0": float(y0),
            "k": float(k),
            "t_end": float(t_end),
            "t": sol.t,
            "y": sol.y[0],
            "y_min": float(np.min(sol.y[0])),
            "y_max": float(np.max(sol.y[0])),
            "y_final": float(sol.y[0][-1]),
        }
