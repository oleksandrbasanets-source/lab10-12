"""Головний модуль програми чисельного аналізу (Варіант 4 — SciPy)."""

import os
from data_manager import DataManager
from numerical_analyzer import NumericalAnalyzer
from visualizer import ResultVisualizer
from exporter import ReportExporter


def read_float(prompt: str, default: float) -> float:
    """Зчитує дійсне число від користувача з підтримкою значення за замовчуванням."""
    raw = input(f"{prompt} [за замовчуванням {default}]: ").strip()
    if not raw:
        return default
    return float(raw.replace(",", "."))


def run_full_pipeline(
    data_manager: DataManager,
    interp_method: str = "cubic",
    integ_a: float = 0.0,
    integ_b: float = 6.0,
    y0: float = 2.0,
    k: float = 0.5,
    t_end: float = 10.0,
    show_plots: bool = True,
) -> dict:
    """Виконує повний цикл аналізу: інтерполяція, апроксимація, інтегрування, ОДР, графіки та експорт."""
    analyzer = NumericalAnalyzer(data_manager.x, data_manager.y)
    visualizer = ResultVisualizer()
    exporter = ReportExporter()

    print("\n[1/4] Виконання інтерполяції та нелінійної апроксимації...")
    interp_res = analyzer.interpolate_data(method=interp_method)
    approx_res = analyzer.approximate_curve()
    p = approx_res["params"]
    print(f"  Параметри моделі: A={p['A']:.4f}, b={p['b']:.4f}, omega={p['omega']:.4f}, phi={p['phi']:.4f}, c={p['c']:.4f}")
    print(f"  Якість апроксимації: R² = {approx_res['r2']:.5f}, RMSE = {approx_res['rmse']:.5f}")

    print(f"\n[2/4] Чисельне інтегрування на відрізку [{integ_a}; {integ_b}]...")
    integ_res = analyzer.integrate_model(integ_a, integ_b)
    print(f"  Метод quad:      {integ_res['quad_value']:.5f} (оцінка похибки: {integ_res['quad_error']:.2e})")
    print(f"  Метод трапецій:  {integ_res['trapezoid_value']:.5f}")
    print(f"  Різниця методів: {integ_res['abs_diff']:.5f}")

    print(f"\n[3/4] Розв'язання ОДР dy/dt = -{k}*y + sin(t), y(0)={y0} на [0; {t_end}]...")
    ode_res = analyzer.solve_ode(y0=y0, k=k, t_end=t_end)
    print(f"  y_min = {ode_res['y_min']:.4f}, y_max = {ode_res['y_max']:.4f}, y({t_end}) = {ode_res['y_final']:.4f}")

    print("\n[4/4] Побудова графіків та експорт результатів...")
    img1 = visualizer.plot_interpolation_and_approximation(
        data_manager.x, data_manager.y, interp_res, approx_res, show=show_plots
    )
    img2 = visualizer.plot_integration(approx_res, integ_res, show=show_plots)
    img3 = visualizer.plot_ode_solution(ode_res, show=show_plots)

    summary = {
        "interpolation_method": interp_method,
        "approximation": {
            "params": approx_res["params"],
            "r2": approx_res["r2"],
            "rmse": approx_res["rmse"],
        },
        "integration": integ_res,
        "ode": {
            "y0": ode_res["y0"],
            "k": ode_res["k"],
            "t_end": ode_res["t_end"],
            "y_min": ode_res["y_min"],
            "y_max": ode_res["y_max"],
            "y_final": ode_res["y_final"],
        },
    }

    csv_file = exporter.export_csv(approx_res)
    json_file = exporter.export_json(summary)
    html_file = exporter.export_html_report(summary, [img1, img2, img3])

    print(f"  Збережено графіки: {img1}, {img2}, {img3}")
    print(f"  Збережено звіти:   {csv_file}, {json_file}, {html_file}")
    return summary


def main():
    """Головне консольне меню програми."""
    data_manager = DataManager("experiment_data.csv")

    if not os.path.exists("experiment_data.csv"):
        data_manager.generate_sample_csv("experiment_data.csv")
        print("Створено демонстраційний файл даних: experiment_data.csv")

    data_loaded = False
    while True:
        print("\nЧИСЕЛЬНИЙ АНАЛІЗ ІЗ ВИКОРИСТАННЯМ SCIPY (ВАРІАНТ 4)")
        print("1. Завантажити дані з файлу (CSV або JSON)")
        print("2. Виконати повний аналіз із параметрами за замовчуванням")
        print("3. Виконати повний аналіз із власними параметрами")
        print("0. Вихід")

        choice = input("Оберіть дію: ").strip()

        try:
            if choice == "0":
                print("Завершення роботи програми.")
                break

            elif choice == "1":
                path = input("Введіть шлях до файлу [experiment_data.csv]: ").strip() or "experiment_data.csv"
                df = data_manager.load_data(path)
                data_loaded = True
                print(f"Успішно завантажено та очищено {len(df)} записів із файлу '{path}'.")
                print(df.head())

            elif choice == "2":
                if not data_loaded:
                    data_manager.load_data("experiment_data.csv")
                    data_loaded = True
                run_full_pipeline(data_manager, show_plots=True)

            elif choice == "3":
                if not data_loaded:
                    data_manager.load_data("experiment_data.csv")
                    data_loaded = True
                method = input("Метод інтерполяції (cubic / linear) [cubic]: ").strip().lower() or "cubic"
                a = read_float("Нижня межа інтегрування a", 0.0)
                b = read_float("Верхня межа інтегрування b", 6.0)
                y0 = read_float("Початкова умова ОДР y(0)", 2.0)
                k = read_float("Коефіцієнт затухання ОДР k", 0.5)
                t_end = read_float("Кінцевий час інтегрування ОДР t_end", 10.0)
                run_full_pipeline(
                    data_manager,
                    interp_method=method,
                    integ_a=a,
                    integ_b=b,
                    y0=y0,
                    k=k,
                    t_end=t_end,
                    show_plots=True,
                )
            else:
                print("Помилка: невідомий пункт меню. Оберіть 0, 1, 2 або 3.")

        except (FileNotFoundError, ValueError, KeyError, RuntimeError, OSError) as err:
            print(f"[ПОМИЛКА]: {err}")


if __name__ == "__main__":
    main()
