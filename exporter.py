"""Модуль для збереження результатів аналізу у форматах CSV, JSON та HTML."""

import json
import pandas as pd


class ReportExporter:
    """Клас для експорту результатів чисельних обчислень у зовнішні файли."""

    def export_csv(self, approx_res: dict, filename: str = "results_table.csv") -> str:
        """Зберігає таблицю розрахованих значень апроксимації у форматі CSV."""
        df = pd.DataFrame({
            "t": approx_res["x_dense"],
            "y_approx": approx_res["y_dense"],
        })
        df.to_csv(filename, index=False)
        return filename

    def export_json(self, summary: dict, filename: str = "results_summary.json") -> str:
        """Зберігає зведені числові показники аналізу у форматі JSON."""
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=4)
        return filename

    def export_html_report(
        self,
        summary: dict,
        plot_files: list,
        filename: str = "summary_report.html",
    ) -> str:
        """Формує підсумковий HTML-звіт із таблицею параметрів та графіками."""
        params = summary["approximation"]["params"]
        integ = summary["integration"]
        ode = summary["ode"]

        images_html = "".join(
            f'<div class="chart"><img src="{img}" alt="{img}"></div>'
            for img in plot_files
        )

        html = f"""<!DOCTYPE html>
<html lang="uk">
<head>
    <meta charset="UTF-8">
    <title>Звіт з чисельного аналізу (SciPy)</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 30px; color: #222; }}
        h1, h2 {{ color: #1b3a57; }}
        table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
        th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
        th {{ background-color: #eef3f8; }}
        .chart {{ margin: 20px 0; text-align: center; }}
        .chart img {{ max-width: 90%; border: 1px solid #ddd; }}
    </style>
</head>
<body>
    <h1>Підсумковий звіт чисельного аналізу (SciPy)</h1>
    <h2>1. Нелінійна апроксимація</h2>
    <table>
        <tr><th>Параметр</th><th>Значення</th></tr>
        <tr><td>A</td><td>{params['A']:.4f}</td></tr>
        <tr><td>b</td><td>{params['b']:.4f}</td></tr>
        <tr><td>omega</td><td>{params['omega']:.4f}</td></tr>
        <tr><td>phi</td><td>{params['phi']:.4f}</td></tr>
        <tr><td>c</td><td>{params['c']:.4f}</td></tr>
        <tr><td>Коефіцієнт детермінації R²</td><td>{summary['approximation']['r2']:.5f}</td></tr>
        <tr><td>RMSE</td><td>{summary['approximation']['rmse']:.5f}</td></tr>
    </table>

    <h2>2. Чисельне інтегрування на [{integ['a']}; {integ['b']}]</h2>
    <table>
        <tr><th>Метод</th><th>Значення інтеграла</th></tr>
        <tr><td>SciPy quad (похибка {integ['quad_error']:.2e})</td><td>{integ['quad_value']:.5f}</td></tr>
        <tr><td>Метод трапецій (trapezoid)</td><td>{integ['trapezoid_value']:.5f}</td></tr>
        <tr><td>Абсолютна різниця</td><td>{integ['abs_diff']:.5f}</td></tr>
    </table>

    <h2>3. Розв'язання ОДР dy/dt = -k·y + sin(t)</h2>
    <table>
        <tr><th>Показник</th><th>Значення</th></tr>
        <tr><td>Початкова умова y(0)</td><td>{ode['y0']}</td></tr>
        <tr><td>Коефіцієнт k</td><td>{ode['k']}</td></tr>
        <tr><td>Інтервал [0; t_end]</td><td>[0; {ode['t_end']}]</td></tr>
        <tr><td>Мінімальне значення y</td><td>{ode['y_min']:.4f}</td></tr>
        <tr><td>Максимальне значення y</td><td>{ode['y_max']:.4f}</td></tr>
        <tr><td>Кінцеве значення y(t_end)</td><td>{ode['y_final']:.4f}</td></tr>
    </table>

    <h2>4. Графічні результати</h2>
    {images_html}
</body>
</html>
"""
        with open(filename, "w", encoding="utf-8") as f:
            f.write(html)
        return filename
