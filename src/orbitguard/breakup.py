"""Стандартная модель разрушения NASA (NASA SBM) в упрощённом виде.

Источник: Johnson N. L. et al. NASA's new breakup model of EVOLVE 4.0 //
Adv. Space Res. 2001. Vol. 28, No. 9. P. 1377–1384. Для сверки формул
есть открытая реализация DLR на C++ (NASA-breakup-model-cpp).

Модель выдаёт синтетическое облако фрагментов: число по степенному
закону от характерного размера Lc, распределение A/m и логнормальный
Δv с изотропным направлением. Упрощения: только параметры космического
аппарата и ступени, без проверки сохранения массы; облако — прогноз, а
не наблюдение. Все величины в СИ, кроме оговорённых.
"""

import dataclasses

import numpy as np

from .catalog import altitude_bands_m, kepler_states, node_minima
from .constants import MIN_ALTITUDE_M

# Порог катастрофического столкновения, Дж/кг (40 Дж/г).
CATASTROPHIC_EMR_J_KG = 40_000.0
# Lc, м: ниже — одномодальное A/m малых фрагментов, выше — двухмодальное.
SMALL_LC_M, LARGE_LC_M = 0.08, 0.11
# Опорные точки кусочно-линейных параметров log10(A/m) от χ = log10(Lc):
# (узлы χ, значения); вне узлов значение постоянное, как в статье.
SPACECRAFT_AM = {
    "alpha": ((-1.95, 0.55), (0.0, 1.0)),
    "mu1": ((-1.1, 0.0), (-0.6, -0.95)),
    "sigma1": ((-1.3, -0.3), (0.1, 0.3)),
    "mu2": ((-0.7, -0.1), (-1.2, -2.0)),
    "sigma2": ((-0.5, -0.3), (0.5, 0.3)),
}
ROCKET_BODY_AM = {
    "alpha": ((-1.4, 0.0), (1.0, 0.5)),
    "mu1": ((-0.5, 0.0), (-0.45, -0.9)),
    "sigma1": ((0.0, 1.0), (0.55, 0.55)),
    "mu2": ((0.0, 1.0), (-0.9, -0.9)),
    "sigma2": ((-1.0, 0.1), (0.28, 0.1)),
}
SMALL_AM = {"mu": ((-1.75, -1.25), (-0.3, -1.0)),
            "sigma": ((-3.5, 0.0), (0.2, 0.2 + 0.1333 * 3.5))}
# log10(Δv, м/с) = наклон · log10(A/m) + сдвиг, σ = 0.4.
DV_LOG = {"collision": (0.9, 2.9), "explosion": (0.2, 1.85)}
DV_SIGMA = 0.4


@dataclasses.dataclass(frozen=True)
class Event:
    """Параметры разрушения.

    Attributes:
        kind: "collision" или "explosion".
        target_mass_kg: Масса разрушаемого объекта, кг.
        projectile_mass_kg: Масса ударника, кг (для взрыва 0).
        impact_speed_mps: Относительная скорость удара, м/с.
        lc_min_m: Наименьший учитываемый размер фрагмента, м.
        lc_max_m: Наибольший размер фрагмента, м.
        scale: Коэффициент S для взрыва (1 — типичная ступень).
        rocket_body: Параметры A/m ступени вместо космического аппарата.
    """

    kind: str
    target_mass_kg: float
    projectile_mass_kg: float = 0.0
    impact_speed_mps: float = 0.0
    lc_min_m: float = 0.1
    lc_max_m: float = 1.0
    scale: float = 1.0
    rocket_body: bool = False


@dataclasses.dataclass(frozen=True)
class Fragments:
    """Синтетические фрагменты одного разрушения.

    Attributes:
        lc_m: Характерный размер, м.
        am_m2_kg: Отношение площади к массе, м²/кг.
        area_m2: Средняя площадь сечения, м².
        mass_kg: Масса, кг.
        dv_mps: (N, 3) приращение скорости в ECI, м/с.
    """

    lc_m: np.ndarray
    am_m2_kg: np.ndarray
    area_m2: np.ndarray
    mass_kg: np.ndarray
    dv_mps: np.ndarray

    def select(self, mask: np.ndarray) -> "Fragments":
        """Отбирает часть фрагментов.

        Args:
            mask: Булев массив длины N.

        Returns:
            Фрагменты, для которых mask истинна.
        """
        return Fragments(*(getattr(self, field.name)[mask]
                           for field in dataclasses.fields(self)))


def is_catastrophic(event: Event) -> bool:
    """Проверяет порог удельной энергии удара 40 Дж/г.

    Args:
        event: Параметры столкновения.

    Returns:
        True, если разрушение полное.
    """
    energy = event.projectile_mass_kg * event.impact_speed_mps**2 / 2
    return energy / event.target_mass_kg >= CATASTROPHIC_EMR_J_KG


def cumulative_count(event: Event, lc_m: np.ndarray | float) -> np.ndarray:
    """Число фрагментов крупнее Lc по степенному закону NASA SBM.

    Args:
        event: Параметры разрушения.
        lc_m: Характерный размер, м.

    Returns:
        N(≥ Lc) — математическое ожидание числа фрагментов.
    """
    lc_m = np.asarray(lc_m, dtype=float)
    if event.kind == "explosion":
        return 6.0 * event.scale * lc_m**-1.6
    if is_catastrophic(event):
        mass = event.target_mass_kg + event.projectile_mass_kg
    else:  # Масса ударника на квадрат скорости в км/с.
        mass = event.projectile_mass_kg * (event.impact_speed_mps / 1e3)**2
    return 0.1 * mass**0.75 * lc_m**-1.71


def _piecewise(table: dict, name: str, chi: np.ndarray) -> np.ndarray:
    """Кусочно-линейный параметр с постоянными краями.

    Args:
        table: Таблица опорных точек.
        name: Имя параметра.
        chi: log10(Lc).

    Returns:
        Значение параметра для каждого χ.
    """
    nodes, values = table[name]
    return np.interp(chi, nodes, values)


def area_to_mass(lc_m: np.ndarray, rng: np.random.Generator,
                 rocket_body: bool = False) -> np.ndarray:
    """Случайное A/m по распределениям NASA SBM.

    Args:
        lc_m: Характерные размеры, м.
        rng: Генератор случайных чисел.
        rocket_body: Параметры ступени вместо космического аппарата.

    Returns:
        A/m, м²/кг.
    """
    chi = np.log10(lc_m)
    table = ROCKET_BODY_AM if rocket_body else SPACECRAFT_AM
    first = rng.random(chi.size) < _piecewise(table, "alpha", chi)
    large = np.where(
        first,
        rng.normal(_piecewise(table, "mu1", chi),
                   _piecewise(table, "sigma1", chi)),
        rng.normal(_piecewise(table, "mu2", chi),
                   _piecewise(table, "sigma2", chi)),
    )
    small = rng.normal(_piecewise(SMALL_AM, "mu", chi),
                       _piecewise(SMALL_AM, "sigma", chi))
    # Между 8 и 11 см доля «крупной» формулы растёт линейно.
    weight = np.clip((lc_m - SMALL_LC_M) / (LARGE_LC_M - SMALL_LC_M), 0, 1)
    use_large = rng.random(chi.size) < weight
    return 10.0 ** np.where(use_large, large, small)


def sample_fragments(event: Event, rng: np.random.Generator) -> Fragments:
    """Генерирует облако фрагментов от lc_min_m до lc_max_m.

    Args:
        event: Параметры разрушения.
        rng: Генератор случайных чисел.

    Returns:
        Фрагменты с размерами, A/m, массами и Δv.
    """
    beta = 1.6 if event.kind == "explosion" else 1.71
    low, high = event.lc_min_m, event.lc_max_m
    count = int(round(float(
        cumulative_count(event, low) - cumulative_count(event, high))))
    # Обратная функция распределения усечённого степенного закона.
    tail = low**-beta - rng.random(count) * (low**-beta - high**-beta)
    lc_m = tail ** (-1 / beta)
    am = area_to_mass(lc_m, rng, event.rocket_body)
    area = np.where(lc_m < 0.00167, 0.540424 * lc_m**2,
                    0.556945 * lc_m**2.0047077)
    slope, shift = DV_LOG[event.kind]
    speed = 10.0 ** rng.normal(slope * np.log10(am) + shift, DV_SIGMA)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return Fragments(lc_m, am, area, area / am, speed[:, None] * direction)


def cloud_states(parent_state: np.ndarray, fragments: Fragments) -> np.ndarray:
    """Состояния фрагментов сразу после разрушения.

    Args:
        parent_state: (6,) состояние объекта в момент разрушения, м и м/с.
        fragments: Фрагменты с Δv.

    Returns:
        (N, 6) состояния в той же системе, м и м/с.
    """
    states = np.repeat(np.asarray(parent_state, float)[None], len(
        fragments.lc_m), axis=0)
    states[:, 3:] += fragments.dv_mps
    return states


def on_orbit(states: np.ndarray) -> np.ndarray:
    """Отмечает фрагменты, оставшиеся на замкнутой орбите выше 100 км.

    Args:
        states: (N, 6) состояния, м и м/с.

    Returns:
        Булев массив: орбита замкнута и перигей выше MIN_ALTITUDE_M.
    """
    perigee = altitude_bands_m(states)[:, 0]
    return np.isfinite(perigee) & (perigee > MIN_ALTITUDE_M)


def _entry_offsets(relative: np.ndarray, radius_m: float,
                   half_s: float) -> np.ndarray:
    """Момент входа в радиус по линейному движению около узла.

    Решает |p + w·τ| = R и берёт меньший корень на полушаге [−h, h].

    Args:
        relative: (K, 6) относительные состояния в узлах, м и м/с.
        radius_m: Радиус, м.
        half_s: Полушаг сетки h, с.

    Returns:
        (K,) смещение τ от узла, с; −h, если пара уже внутри.
    """
    position, velocity = relative[:, :3], relative[:, 3:]
    speed2 = np.maximum(np.einsum("ij,ij->i", velocity, velocity), 1e-12)
    along = np.einsum("ij,ij->i", position, velocity)
    gap = np.einsum("ij,ij->i", position, position) - radius_m**2
    root = np.sqrt(np.maximum(along**2 - speed2 * gap, 0.0))
    return np.clip((-along - root) / speed2, -half_s, half_s)


def first_encounters(cloud: np.ndarray, others: np.ndarray | None,
                     times_s: np.ndarray, radius_m: float) -> np.ndarray:
    """Первый вход каждой пары в радиус опасного сближения.

    Те же векторный Кеплер и линейный минимум на шаге, что в скрининге
    каталога (catalog.screen), без возмущений. Момент входа уточняется
    по линейной модели внутри полушага и горизонта прогноза.

    Args:
        cloud: (N, 6) объекты на t = 0, м и м/с.
        others: (M, 6) другие объекты на t = 0 или None — тогда пары
            внутри cloud без повторов.
        times_s: (T,) равномерная сетка, с.
        radius_m: Радиус опасного сближения, м.

    Returns:
        Моменты первого входа пар по возрастанию, с.
    """
    step = float(times_s[1] - times_s[0])
    mine = kepler_states(cloud, times_s)
    tracks = mine if others is None else kepler_states(others, times_s)
    found = [np.empty(0)]
    edge_shift_s = np.array([step / 4, -step / 4])[:, None]
    for index, track in enumerate(tracks):
        relative = (mine[index + 1:] if others is None else mine) - track[None]
        close = node_minima(relative, step) < radius_m
        # Центры крайних полушагов сдвинуты внутрь горизонта.
        edges = relative[:, (0, -1), :]
        edges[..., :3] += edge_shift_s * edges[..., 3:]
        close[:, (0, -1)] = node_minima(edges, step / 2) < radius_m
        pairs = np.flatnonzero(close.any(axis=1))
        nodes = close[pairs].argmax(axis=1)
        offsets = _entry_offsets(relative[pairs, nodes], radius_m, step / 2)
        found.append(np.clip(times_s[nodes] + offsets, times_s[0],
                             times_s[-1]))
    return np.sort(np.concatenate(found))
