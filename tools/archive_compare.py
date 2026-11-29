"""Сверка прогноза OrbitGuard с архивной эфемеридой CCSDS OEM.

Берёт OEM-файлы (по умолчанию все *.txt и *.oem из data/), начальное
состояние — первая точка файла (или первая после --start-hours),
считает траекторию RK45 с наборами сил из orbitguard.archive.FORCE_SETS
и печатает ошибку положения через 1, 6 и 24 ч и RMS за интервал.
Манёвры внутри интервала (таблица событий NASA и скачок большой
полуоси) печатаются отдельно: ошибка после них не относится к модели сил.

Запуск: python tools/archive_compare.py [файлы ...] [--hours 24]
        [--start-hours 0] [--json out.json]
"""

import argparse
import datetime
import json
import math
import pathlib
import sys

from orbitguard import archive

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"
OEM_SUFFIXES = (".txt", ".oem")


def data_files(folder: pathlib.Path = DATA_DIR) -> list[pathlib.Path]:
    """OEM-файлы в папке data/.

    Args:
        folder: Папка с файлами.

    Returns:
        Пути, отсортированные по имени.
    """
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in OEM_SUFFIXES and p.is_file())


def _km(value_m: float | None) -> str:
    """Ошибка в километрах для таблицы.

    Args:
        value_m: Ошибка, м, или None.

    Returns:
        Текст «1.34» или «—».
    """
    if value_m is None:
        return "—"
    return f"{value_m / archive.METERS_PER_KM:.2f}"


def report(result: archive.Comparison) -> str:
    """Текстовая таблица сверки.

    Args:
        result: Итог archive.compare.

    Returns:
        Многострочный текст.
    """
    hours = [t / archive.SECONDS_PER_HOUR for t in archive.REPORT_TIMES_S]
    head = "".join(f"{f'{h:g} ч, км':>12}" for h in hours)
    lines = [
        f"{result.object_name}: {result.start:%Y-%m-%d %H:%M} – "
        f"{result.end:%Y-%m-%d %H:%M} UTC",
        f"{'силы':<24}{head}{'RMS, км':>12}",
    ]
    for case in result.cases:
        cells = "".join(f"{_km(case.error_at(t)):>12}"
                        for t in archive.REPORT_TIMES_S)
        lines.append(f"{case.label:<24}{cells}{_km(case.rms_m):>12}")
    for maneuver in result.maneuvers:
        jump = ("" if math.isnan(maneuver.da_m)
                else f", Δa {maneuver.da_m:+.0f} м")
        moment = result.start + datetime.timedelta(seconds=maneuver.t_s)
        lines.append(f"! манёвр {moment:%Y-%m-%d %H:%M} UTC "
                     f"({maneuver.t_s / archive.SECONDS_PER_HOUR:.1f} ч): "
                     f"{maneuver.source}{jump}")
    return "\n".join(lines)


def to_json(result: archive.Comparison, path: pathlib.Path) -> dict:
    """Итог сверки в виде словаря для JSON.

    Args:
        result: Итог archive.compare.
        path: Исходный файл.

    Returns:
        Словарь с периодом, манёврами и ошибками по узлам.
    """
    return {
        "file": path.name,
        "object": result.object_name,
        "start": result.start.isoformat(),
        "end": result.end.isoformat(),
        "maneuvers": [
            {"t_s": m.t_s, "da_m": None if math.isnan(m.da_m) else m.da_m,
             "source": m.source} for m in result.maneuvers],
        "cases": {
            case.label: {
                "t_s": case.t_s.tolist(), "error_m": case.error_m.tolist(),
                "rms_m": case.rms_m,
                **{f"error_{t / archive.SECONDS_PER_HOUR:g}h_m":
                   case.error_at(t) for t in archive.REPORT_TIMES_S},
            } for case in result.cases},
    }


def main(argv: list[str] | None = None) -> int:
    """Разбирает аргументы и печатает сверку по каждому файлу.

    Args:
        argv: Аргументы командной строки без имени программы.

    Returns:
        Код выхода: 0 — успех, 1 — нет файлов или файл не прочитан.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=pathlib.Path,
                        help="OEM-файлы; по умолчанию все из data/")
    parser.add_argument("--hours", type=float, default=24.0,
                        help="длина сверки, ч (по умолчанию 24)")
    parser.add_argument("--start-hours", type=float, default=0.0,
                        help="начало сверки от первой точки файла, ч")
    parser.add_argument("--json", type=pathlib.Path,
                        help="сохранить ошибки по узлам в JSON")
    args = parser.parse_args(argv)
    files = args.files or data_files()
    if not files:
        print(f"Нет OEM-файлов в {DATA_DIR}", file=sys.stderr)
        return 1
    results, code = [], 0
    for path in files:
        try:
            result = archive.compare(
                archive.read_oem(path),
                horizon_s=args.hours * archive.SECONDS_PER_HOUR,
                start_s=args.start_hours * archive.SECONDS_PER_HOUR)
        except (OSError, ValueError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            code = 1
            continue
        print(f"[{path.name}]\n{report(result)}\n")
        results.append(to_json(result, path))
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False),
                             encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
