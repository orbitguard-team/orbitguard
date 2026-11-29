"""Строит синтетический каталог (.npy и SQLite) для прототипа скрининга.

Спутник и главный фрагмент взяты из dangerous_feasible. Остальные N
объектов случайны (seed фиксирован): LEO 300–1500 км, часть в оболочке
спутника, немного MEO/GEO и ступеней на GTO. Добавляется «ловушка» —
активный спутник, проходящий в 300 м от траектории после манёвра,
выбранного без учёта соседей. Выбор с учётом каталога должен его отвергнуть.

Все орбиты синтетические. Ловушка строится обратным численным переносом
с моделью сил базового сценария (J2, атмосфера, Луна, Солнце), поэтому
эффект сохраняется при расчёте с этими возмущениями.

Запуск: python tools/build_catalog.py [--count N] [--out DIR] [--seed S]
"""

import argparse
import dataclasses
import math
import os
import pathlib
import sys

import numpy as np

import build_scenarios as bs
from orbitguard import catalog, models, propagation, scenarios
from orbitguard.constants import EARTH_RADIUS_M, MU_EARTH_M3_S2

BASE_PATH = bs.OUT_DIR / "dangerous_feasible.json"
DEFAULT_OUT = bs.ROOT / "catalogs" / "demo"
PRIMARY_ID, TRAP_ID = 90_001, 90_100
MAX_TRAPS = 3
TRAP_TIMES_S = (13_800.0, 13_200.0, 12_600.0, 11_700.0)
TRAP_MISS_M = 300.0
# Без манёвра ловушка дальше порога хотя бы в столько раз. Встречи под
# большим углом: смещение вдоль орбиты почти параллельно v_rel и мало
# меняет промах, поэтому запас 1.2, а не больше.
TRAP_CLEAR_FACTOR = 1.2
TRAP_ORBIT = bs.OrbitShape(perigee_alt_m=400e3, apogee_alt_m=450e3,
                           inclination_deg=97.4)
PHYSICS = {  # mass_kg, area_m2, cd по типу KINDS
    0: (0.4, 0.03, 2.2), 1: (150.0, 1.5, 2.2), 2: (1_500.0, 12.0, 2.2),
}
TRAP_PHYSICS = dict(zip(("mass_kg", "area_m2", "cd"), PHYSICS[1]))
# Доли населения: оболочка спутника, прочий LEO, MEO, GEO, GTO.
MIX = (0.10, 0.80, 0.04, 0.04, 0.02)
INCLINATIONS_DEG = (51.6, 53.0, 65.0, 82.6, 86.4, 97.5, 98.6)


def _states(perigee_m: np.ndarray, apogee_m: np.ndarray,
            inclination_rad: np.ndarray, rng: np.random.Generator
            ) -> np.ndarray:
    """Векторно: элементы со случайными углами → состояния ECI.

    Args:
        perigee_m: (N,) высоты перигея, м.
        apogee_m: (N,) высоты апогея, м.
        inclination_rad: (N,) наклонения, рад.
        rng: Генератор случайных чисел.

    Returns:
        (N, 6) состояния, м и м/с.
    """
    count = perigee_m.size
    rp, ra = perigee_m + EARTH_RADIUS_M, apogee_m + EARTH_RADIUS_M
    sma, ecc = (rp + ra) / 2, (ra - rp) / (ra + rp)
    raan, argp, nu = rng.uniform(0, 2 * math.pi, (3, count))
    p = sma * (1 - ecc**2)
    radius = p / (1 + ecc * np.cos(nu))
    pos_pf = np.stack((radius * np.cos(nu), radius * np.sin(nu),
                       np.zeros(count)), axis=1)
    speed = np.sqrt(MU_EARTH_M3_S2 / p)
    vel_pf = np.stack((-speed * np.sin(nu), speed * (ecc + np.cos(nu)),
                       np.zeros(count)), axis=1)
    c_o, s_o = np.cos(raan), np.sin(raan)
    c_w, s_w = np.cos(argp), np.sin(argp)
    c_i, s_i = np.cos(inclination_rad), np.sin(inclination_rad)
    rot = np.array([
        [c_o * c_w - s_o * s_w * c_i, -c_o * s_w - s_o * c_w * c_i],
        [s_o * c_w + c_o * s_w * c_i, -s_o * s_w + c_o * c_w * c_i],
        [s_w * s_i, c_w * s_i],
    ]).transpose(2, 0, 1)  # (N, 3, 2)
    return np.concatenate((np.einsum("nij,nj->ni", rot, pos_pf[:, :2]),
                           np.einsum("nij,nj->ni", rot, vel_pf[:, :2])),
                          axis=1)


def population(count: int, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray]:
    """Случайная популяция объектов.

    Args:
        count: Число объектов.
        rng: Генератор случайных чисел.

    Returns:
        Коды типов (N,) и состояния (N, 6).
    """
    group = rng.choice(len(MIX), size=count, p=MIX)
    perigee = np.empty(count)
    apogee = np.empty(count)
    spans = {0: (380e3, 480e3), 1: (300e3, 1_500e3), 2: (19_000e3, 23_000e3),
             3: (35_700e3, 35_870e3)}
    for key, (low, high) in spans.items():
        sel = group == key
        a = rng.uniform(low, high, (2, sel.sum()))
        perigee[sel], apogee[sel] = a.min(axis=0), a.max(axis=0)
    gto = group == 4
    perigee[gto] = rng.uniform(200e3, 600e3, gto.sum())
    apogee[gto] = rng.uniform(35_000e3, 36_000e3, gto.sum())
    inclination = np.radians(rng.choice(INCLINATIONS_DEG, count)
                             + rng.normal(0, 0.5, count))
    inclination[group == 3] = np.radians(rng.uniform(0, 1, (group == 3).sum()))
    kinds = np.where(gto, 2, rng.choice((0, 1), size=count, p=(0.85, 0.15)))
    return kinds.astype(np.int8), _states(perigee, apogee, inclination, rng)


def _with(cat: catalog.Catalog, kind: int, state: np.ndarray,
          ident: int, name: str) -> catalog.Catalog:
    """Каталог с добавленным объектом в начале.

    Args:
        cat: Исходный каталог.
        kind: Код типа.
        state: Состояние (6,).
        ident: Идентификатор.
        name: Имя объекта.

    Returns:
        Новый каталог.
    """
    return dataclasses.replace(
        cat, ids=np.concatenate(([ident], cat.ids)),
        kinds=np.concatenate(([kind], cat.kinds)).astype(np.int8),
        states=np.vstack((state, cat.states)),
        params=np.vstack((PHYSICS[kind], cat.params)),
        names={**cat.names, ident: name})


def _away_angle_deg(sat: np.ndarray, debris_v_mps: np.ndarray,
                    away: np.ndarray) -> float:
    """Угол промаха, направленного по проекции away на плоскость встречи.

    Оси те же, что в build_scenarios: «радиальная» ось — проекция
    направления на спутник на плоскость, перпендикулярную относительной
    скорости, вторая — v_rel × первая.

    Args:
        sat: Состояние спутника в момент встречи (6,).
        debris_v_mps: Скорость объекта (3,), м/с.
        away: Направление (3,), от которого промах уводит объект.

    Returns:
        miss_angle_deg для bs.Encounter.
    """
    axis_v = sat[3:] - debris_v_mps
    axis_v = axis_v / np.linalg.norm(axis_v)
    unit = sat[:3] / np.linalg.norm(sat[:3])
    axis_r = unit - (unit @ axis_v) * axis_v
    axis_r = axis_r / np.linalg.norm(axis_r)
    return math.degrees(math.atan2(away @ np.cross(axis_v, axis_r),
                                   away @ axis_r))


def trap_state(base: models.Scenario, impulse: models.Impulse,
                t_s: float) -> np.ndarray:
    """Состояние на эпохе объекта в 300 м от спутника после impulse в t_s.

    Промах направлен от траектории без манёвра: так ловушка дальше всего
    от спутника, пока манёвра нет.

    Args:
        base: Базовый сценарий.
        impulse: Манёвр, против которого строится ловушка.
        t_s: Момент сближения, с.

    Returns:
        Состояние (6,) на эпохе.
    """
    span = (0.0, base.horizon_s)
    nominal = propagation.propagate(
        base.satellite, base.epoch, span, base.forces,
        numerics=base.numerics).state_at(t_s)
    after = propagation.propagate(
        base.satellite, base.epoch, span, base.forces,
        numerics=base.numerics, impulses=(impulse,)).state_at(t_s)
    probe = bs.Encounter(tca_s=t_s, debris_orbit=TRAP_ORBIT,
                         debris_descending=False, debris_outbound=True,
                         miss_m=0.0, miss_angle_deg=0.0)
    velocity = bs.debris_state_at_tca(after, probe)[3:]
    angle = _away_angle_deg(after, velocity, after[:3] - nominal[:3])
    encounter = dataclasses.replace(probe, miss_m=TRAP_MISS_M,
                                    miss_angle_deg=angle)
    at_t = bs.debris_state_at_tca(after, encounter)
    return bs.shift_state(at_t, TRAP_PHYSICS, t_s, 0.0)


def build(count: int, seed: int
          ) -> tuple[catalog.Catalog, catalog.FleetResult]:
    """Каталог с ловушкой и результат выбора манёвра.

    Args:
        count: Число случайных объектов.
        seed: Seed генератора.

    Returns:
        Каталог и результат select_maneuver.

    Raises:
        RuntimeError: Ни один момент ловушки не дал нужного эффекта.
    """
    rng = np.random.default_rng(seed)
    base = scenarios.load_scenario(BASE_PATH)
    kinds, states = population(count, rng)
    plain = catalog.Catalog(
        "demo", base, np.arange(1, count + 1), kinds, states,
        np.array([PHYSICS[int(k)] for k in kinds]).reshape(-1, 3),
        source=(f"Синтетический каталог прототипа: tools/build_catalog.py, "
                f"N={count}, seed={seed}, ловушки — с моделью сил сценария."))
    plain = _with(plain, 0, base.debris.state0, PRIMARY_ID,
                  "Фрагмент i=82.6° №1 (главная угроза)")
    first = catalog.select_maneuver(plain)
    if first.status is not models.Status.FEASIBLE:
        raise RuntimeError(f"Без ловушки статус {first.status.value}")
    cat, result, target = plain, first, first.naive
    for number in range(1, MAX_TRAPS + 1):
        cat, result = _add_trap(cat, target, number)
        if result.status is not models.Status.FEASIBLE:
            raise RuntimeError(f"С ловушкой статус {result.status.value}")
        if (result.best.dv_mps > first.best.dv_mps + 1e-9
                or number == MAX_TRAPS):
            return cat, result
        target = result.best
    raise RuntimeError("Ловушки не сделали дешёвый манёвр недопустимым")


def _add_trap(cat: catalog.Catalog, target: models.Impulse, number: int
              ) -> tuple[catalog.Catalog, catalog.FleetResult]:
    """Добавляет ловушку против target; она не опасна без манёвра.

    Args:
        cat: Каталог.
        target: Манёвр, который ловушка делает недопустимым.
        number: Номер ловушки.

    Returns:
        Каталог с ловушкой и новый результат.

    Raises:
        RuntimeError: Ни один момент ловушки не подошёл.
    """
    base = cat.base
    for t_s in TRAP_TIMES_S:
        name = f"Активный спутник SSO-{number + 1} (ловушка)"
        trial = _with(cat, 1, trap_state(base, target, t_s),
                      TRAP_ID + number, name)
        result = catalog.select_maneuver(trial)
        trap = next((r for r in result.rows if r.name == name), None)
        if (result.status is models.Status.FEASIBLE
                and not _same(result.best, target)
                and (trap is None or trap.before is None
                     or trap.before.distance_m
                         > TRAP_CLEAR_FACTOR * base.safe_distance_m)):
            return trial, result
    raise RuntimeError("Не удалось построить ловушку")


def _same(first: models.Impulse | None, second: models.Impulse | None) -> bool:
    """Совпадают ли импульсы.

    Args:
        first: Первый импульс.
        second: Второй импульс.

    Returns:
        True при равных времени и векторе.
    """
    if first is None or second is None:
        return first is second
    return (first.t_s == second.t_s
            and np.array_equal(first.dv_eci_mps, second.dv_eci_mps))


def main(argv: list[str] | None = None) -> int:
    """Пишет каталог и печатает воронку и таблицу соседей."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    cat, result = build(args.count, args.seed)
    out = args.out.resolve()
    catalog.save_catalog(
        out, name=f"demo-{len(cat.ids)}",
        base_scenario=os.path.relpath(BASE_PATH, out),
        ids=cat.ids, kinds=cat.kinds, states=cat.states, params=cat.params,
        names=cat.names, source=cat.source)
    catalog.save_catalog_sqlite(
        out / "catalog.sqlite3",
        dataclasses.replace(cat, name=f"demo-{len(cat.ids)}"),
        base_scenario=os.path.relpath(BASE_PATH, out))
    stats = result.stats
    print(f"{out}: {stats.total} объектов → по высотам {stats.after_altitude}"
          f" → скрининг {stats.flagged}; статус {result.status.value}")
    print(f"  выбран {result.best.dv_mps:.3f} м/с при t={result.best.t_s:g} с;"
          f" без соседей {result.naive.dv_mps:.3f} м/с"
          f" при t={result.naive.t_s:g} с")
    for check in result.checks:
        print(f"  кандидат t={check.impulse.t_s:6g} T={check.rtn_mps[1]:+.3f}"
              f" ok={check.admissible} {check.worst_name} {check.reason}")
    far = "    далеко"
    for row in result.rows:
        before = f"{row.before.distance_m:10.0f}" if row.before else far
        after = f"{row.after.distance_m:10.0f}" if row.after else far
        print(f"  {row.name:40s} {before} {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
