"""EDS: what X-ray spectra mean, registered as view kinds through ``register_kind``.

The generic views (``asyncroscopy.data.views``) find peaks; this module says which X-ray lines could make them, which
are detector artefacts (Si escape, sum peaks, the window's rise of the continuum), and which elements best explain
them. ``spectrum`` and ``spectrum_image`` are re-registered with this knowledge, ``composition`` is added.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from asyncroscopy.data.reference import lines_by_element as _lines_by_element, xray_lines as _xray_lines
from asyncroscopy.data.views import (
    Axis,
    Dataset,
    Kind,
    LineDomain,
    PeakRow,
    ViewOptions,
    _fmt,
    _png,
    _read,
    _real,
    energy_axis,
    line_kind,
    line_peaks as _line_peaks,
    register_kind,
    spectrum_image_kind,
)

# Below WINDOW_RISE_EV an EDS peak must also stand RISE_SIGMA above a smooth curve fitted around it.
# The detector window bends the continuum into a broad rise near 0.6 keV.
WINDOW_RISE_EV = 1200.0
RISE_HALF_WIDTHS = 3.0
RISE_SIGMA = 3.0
SI_ESCAPE_EV = 1740.0
# Silicon-drift EDS detector resolution, as the twin models it in twin/eds_model.py.
EDS_FWHM_MN_KA_EV = 130.0
MN_KA_EV = 5895.0


def eds_fwhm_ev(energy_ev: Any) -> np.ndarray:
    """Silicon-drift detector line width at an energy (eV), at least 30 eV."""
    return np.sqrt(np.maximum(EDS_FWHM_MN_KA_EV**2 + 2.5 * (np.asarray(energy_ev, dtype=np.float64) - MN_KA_EV), 30.0**2))


def xray_candidates(energy_ev: float, tolerance_ev: float, peaks_ev: list[float] | None = None, energy_max_ev: float = math.inf) -> str:
    """The lines that could make a peak, nearest first; "unidentified" when lines are near but none could.

    A line could not when it is a minor line whose family's main line has no peak, or when it is not in its element's
    main family (K if in range, else L, else M) and that family's main line has no peak. A carbon peak was once listed as Ca L and Ag M lines and read as both; listing them as
    "less likely" still had them named as present (qwen runs 2026-11-03), so they are left out.
    """
    near = sorted((abs(e - energy_ev), name, w) for e, name, w in _xray_lines() if abs(e - energy_ev) <= tolerance_ev)
    likely = [name for _d, name, weight in near if peaks_ev is None or not _unlikely_line(name, weight, peaks_ev, energy_max_ev)]
    if near and not likely:
        return "unidentified: no element whose main lines are present has a line here"
    return ", ".join(likely[:3])


def _unlikely_line(name: str, weight: float, peaks_ev: list[float], energy_max_ev: float) -> str:
    element, line = name.split(" ", 1)
    lines = _lines_by_element()[element]
    _w, top_energy, top_line = max((w, e, l) for e, l, w in lines if l[0] == line[0])
    if weight < _w and not _seen(top_energy, peaks_ev):
        return f"minor line, no {element} {top_line} peak at {top_energy:.0f} eV"
    # The element's main family is its K lines when they are in range, else its L lines, else its M lines.
    main = next((f for f in "KLM" if any(l[0] == f and e <= energy_max_ev for e, l, _w in lines)), line[0])
    if line[0] == main:
        return ""
    _w, main_energy, main_line = max((w, e, l) for e, l, w in lines if l[0] == main and e <= energy_max_ev)
    return "" if _seen(main_energy, peaks_ev) else f"no {element} {main_line} peak at {main_energy:.0f} eV"


def _seen(energy_ev: float, peaks_ev: list[float]) -> bool:
    return any(abs(p - energy_ev) <= float(eds_fwhm_ev(energy_ev)) / 2 for p in peaks_ev)


def is_xray(ds: Dataset) -> bool:
    words = " ".join(str(ds.attrs.get(k, "")) + " " + str(ds.parent_attrs.get(k, "")) for k in ("detector", "acquisition_type", "technique")).lower()
    return "eds" in words or "edx" in words or "x-ray" in words or "xray" in words


def _width_channels(x: np.ndarray, axis: Axis, step: int) -> Any:
    return eds_fwhm_ev(x) / abs(axis.scale * step) if axis.scale else 3.0


def _name_peaks(rows: list[PeakRow], x: np.ndarray, y: np.ndarray, axis: Axis, step: int, fwhm: Any) -> list[PeakRow]:
    """Notes for the peaks of an X-ray spectrum, given strongest (by significance) first: artefacts, the detector window's
    rise, then candidate lines. Every peak is known before any is named, so a line can be checked against its element's other lines."""
    noted: list[PeakRow] = []
    for position, net, sigma, index, _note in rows:
        if abs(position) <= ZERO_PEAK_EV:
            note = ZERO_PEAK_NOTE
        else:
            note = _artefact(position, [row[0] for row in noted if row[4] != ZERO_PEAK_NOTE], _line_tolerance(position, axis, step))
        noted.append((position, net, sigma, index, note))
    indices = [row[3] for row in noted]
    noted = [
        (e, net, sig, i, WINDOW_RISE_NOTE if not note and e < WINDOW_RISE_EV and _line_sigma(y, fwhm, i, indices) <= RISE_SIGMA else note)
        for e, net, sig, i, note in noted
    ]
    positions = [row[0] for row in noted if row[4] not in (WINDOW_RISE_NOTE, ZERO_PEAK_NOTE)]
    top = float(np.nanmax(x)) if x.size else math.inf
    named = [(e, net, sig, i, note or xray_candidates(e, _line_tolerance(e, axis, step), positions, top)) for e, net, sig, i, note in noted]
    counts = bool(y.size) and float(np.nanmin(y)) >= 0 and np.allclose(y, np.round(y))
    return [(e, net, sig, i, note + (_evidence(e, net, note, x, y, positions, top) if counts else UNCHECKED + "the data are not integer counts")
             if note_elements(note) else note) for e, net, sig, i, note in named]


# Whether a peak's element is identified or only tentative (Newbury, Microsc. Microanal. 11 (2005) 545 and Scanning 31
# (2009) 91; Goldstein et al., Scanning Electron Microscopy and X-ray Microanalysis, 4th ed. (2018)). An element is
# tentative when (a) no other line of it confirms it: each other line of the same family (K-M3 for K-L3, the L-M and
# L-N lines for L3-M5, ...) would, at its relative intensity, stay below the decision level, or should be there and is
# not, and no main line of its other families has a found peak; or when (b) a line of another element lies within the
# uncertainty of the peak's centroid, sqrt((FWHM / (2.355 sqrt(N_net)))^2 + calibration^2).
TENTATIVE = "; tentative: "
UNCHECKED = "; not checked: "
DECISION_Z = 1.645  # Currie's critical level L_C for a false positive rate of 5 %
CALIBRATION_EV = 5.0  # assumed standard error of the energy calibration; the data do not give it
CENTROID_SIGMAS = 2.0  # lines within this many standard errors of the centroid are not told apart


def _net_at(energy: float, x: np.ndarray, y: np.ndarray, peaks_ev: list[float]) -> tuple[float, float] | None:
    """Net counts within +-FWHM/2 of ``energy`` and Currie's decision level for them. The background is the mean of
    the side bands 1 to 3 FWHM away, without the channels within one FWHM of a found peak; the decision level counts
    the error of that estimate (Currie 1968)."""
    width, offset = float(eds_fwhm_ev(energy)), np.abs(x - energy)
    clear = np.all([np.abs(x - p) > float(eds_fwhm_ev(p)) for p in peaks_ev], axis=0) if peaks_ev else True
    inside, side = offset <= width / 2, (offset > width) & (offset <= 3 * width) & clear
    if not inside.any() or not side.any():
        return None
    background = float(np.mean(y[side])) * int(inside.sum())
    return float(y[inside].sum()) - background, DECISION_Z * math.sqrt(max(background, 1.0) * (1 + inside.sum() / side.sum()))


def _peaks_of(lines: list[tuple[float, str, float]]) -> list[tuple[float, str, float]]:
    """A family's lines as the detector sees them: lines nearer than half the line width make one peak, at the weighted
    energy, named by its strongest line, with the summed relative intensity (K-L2 and K-L3 make one K-alpha peak)."""
    groups: list[list[tuple[float, str, float]]] = []
    for line in sorted(lines):
        if groups and line[0] - groups[-1][-1][0] <= float(eds_fwhm_ev(line[0])) / 2:
            groups[-1].append(line)
        else:
            groups.append([line])
    return [(sum(e * w for e, _l, w in g) / sum(w for *_x, w in g), max(g, key=lambda r: r[2])[1], sum(w for *_x, w in g)) for g in groups]


def _confirmation(element: str, energy: float, net: float, x: np.ndarray, y: np.ndarray, peaks_ev: list[float], top: float) -> str:
    """"" when another peak of the family that makes this peak is found as strong as it should be, or the main line of
    another of the element's families has a found peak (Fe K confirms Fe L); else why the element is not confirmed."""
    lines = _lines_by_element()[element]
    family = min(lines, key=lambda row: abs(row[0] - energy))[1][0]
    for other in {l[0] for _e, l, _w in lines} - {family}:
        main = max((row for row in lines if row[1][0] == other and row[0] <= top), key=lambda row: row[2], default=None)
        if main is not None and abs(main[0] - energy) > float(eds_fwhm_ev(energy)) and _seen(main[0], peaks_ev):
            return ""
    peaks = _peaks_of([row for row in lines if row[1][0] == family])
    made = min(peaks, key=lambda row: abs(row[0] - energy))
    others = sorted((p for p in peaks if p is not made and x[0] <= p[0] <= top), key=lambda row: -row[2])
    reason = f"{element}: no other line of {element} in the spectrum's range confirms {element} {made[1]}"
    for e, line, weight in others:
        found = _net_at(e, x, y, peaks_ev)
        if found is None:
            continue
        expected, (got, level) = net * weight / made[2], found  # relative intensities as generated; detector efficiency left out
        if expected >= level and got >= level:
            return ""
        if reason.endswith(f"confirms {element} {made[1]}"):  # the strongest confirming peak says why
            reason = (f"{element}: {element} {line} at {e:.0f} eV would have about {expected:.0f} counts, below the decision level "
                      f"{level:.0f}, so it cannot confirm" if expected < level else
                      f"{element}: {element} {line} at {e:.0f} eV should have about {expected:.0f} counts and has {got:.0f}, "
                      f"below the decision level {level:.0f}")
    return reason


def _evidence(energy: float, net: float, note: str, x: np.ndarray, y: np.ndarray, positions: list[float], top: float) -> str:
    """The tentative part of an element peak's note ("" when every element it names is identified)."""
    sigma = math.hypot(float(eds_fwhm_ev(energy)) / (2.355 * math.sqrt(max(net, 1.0))), CALIBRATION_EV)  # centroid error (eV)
    reach = CENTROID_SIGMAS * sigma
    near = {name.split(" ")[0] for e, name, w in _xray_lines()
            if abs(e - energy) <= reach and not _unlikely_line(name, w, positions, top)}
    reasons = []
    for element in sorted(note_elements(note)):
        rivals = sorted(near - {element})
        if rivals:
            reasons.append(f"{element}: a line of {', '.join(rivals)} is also within {reach:.0f} eV of the peak")
        else:
            reasons.append(_confirmation(element, energy, net, x, y, positions, top))
    reasons = [r for r in reasons if r]
    return TENTATIVE + "; ".join(reasons) if reasons else ""


def candidates_of(note: str) -> str:
    """A peak's note without the evidence after its candidate lines."""
    return note.split("; ", 1)[0]


def tentative_elements(note: str) -> set[str]:
    """The elements a peak's note names as tentative."""
    _, _, evidence = note.partition(TENTATIVE)
    return {part.split(":", 1)[0] for part in evidence.split("; ") if ":" in part} if evidence else set()


WINDOW_RISE_NOTE = "unidentified: a broad rise of the continuum (the detector window), not an X-ray line"
# Detectors whose axis starts below zero show a noise peak at zero energy. No element has a line that low.
ZERO_PEAK_EV = 60.0
ZERO_PEAK_NOTE = "the detector's zero-energy noise peak: in every spectrum, not an X-ray line and not an element"


def _line_sigma(values: np.ndarray, fwhm_channels: Any, index: int, others: list[int]) -> float:
    """How many sigmas a line-width peak at ``index`` stands above a smooth (quadratic) curve fitted with it.

    The detector window bends the low-energy continuum into a rise near 0.6 keV that the running background takes
    for a peak, which then read as O or F (qwen runs 2026-11-03; 93 of 288 twin spectra without O or F). A quadratic
    takes that rise; a carbon K peak on it keeps its line-width shape. Other peaks in the window are fitted with it.
    """
    y = np.nan_to_num(np.asarray(values, dtype=np.float64))
    width = np.broadcast_to(np.asarray(fwhm_channels, dtype=np.float64), y.shape)
    reach = max(2, int(round(RISE_HALF_WIDTHS * float(width[index]))))
    lo, hi = max(0, index - reach), min(y.size, index + reach + 1)
    x = np.arange(lo, hi, dtype=np.float64)
    u = (x - index) / reach
    centres = [index] + [j for j in others if lo <= j < hi and j != index]
    columns = [np.ones_like(u), u, u * u] + [np.exp(-0.5 * ((x - j) / (max(float(width[j]), 1.0) / 2.355)) ** 2) for j in centres]
    weight = 1.0 / np.sqrt(np.maximum(y[lo:hi], 1.0))  # Poisson weights, where the variance equals the counts
    design = np.stack(columns, axis=1) * weight[:, None]
    if design.shape[0] <= design.shape[1]:
        return math.inf  # too few channels to tell, so keep the peak
    coefficients, *_ = np.linalg.lstsq(design, y[lo:hi] * weight, rcond=None)
    variance = float(np.linalg.pinv(design.T @ design)[3, 3])
    return float(coefficients[3]) / math.sqrt(max(variance, 1e-300))


def _line_tolerance(energy_ev: float, axis: Axis, step: int) -> float:
    """Half the line width, or all of it below 1 keV: there the detector window cuts the background steeply and a
    peak's top shifts up (a carbon K peak, 277 eV, is found at 298 to 308 eV)."""
    width = float(eds_fwhm_ev(energy_ev))
    return max(width if energy_ev < 1000.0 else width / 2, 2 * abs(axis.scale * step))


def _artefact(energy: float, stronger: list[float], tolerance: float) -> str:
    """A note when an EDS peak may be a Si escape or a sum (pile-up) peak of a stronger one."""
    for e in stronger:
        if abs(energy - (e - SI_ESCAPE_EV)) <= tolerance:
            return f"possible Si escape peak of the {_fmt(e)} eV peak"
        if abs(energy - 2 * e) <= tolerance:
            return f"possible sum peak (2 x {_fmt(e)} eV)"
    return ""


def note_elements(note: str) -> set[str]:
    """The elements a peak's note says could make it: none for an escape, sum or unidentified peak."""
    note = candidates_of(note)
    if not note or note == ZERO_PEAK_NOTE or note.startswith(("possible", "unidentified")):
        return set()
    return {c.strip().split(" ")[0] for c in note.split(",") if c.strip()}


def likely_elements(rows: list[tuple], share: float = 0.25) -> str:
    """The fewest elements that explain the peaks, as the share of the peak signal (summed sigma) each explains:
    "Au 85%, Pt 7%", kept while an element explains at least ``share`` of what the best one does.

    The element explaining the most of what is left takes its peaks, then the next; elements tied on the same peaks
    share them. Every element that could make a peak once got all of it: a Pd particle's weaker L lines read as Cd and
    In too, and one peak as "Ca 100%, Ag 100%" (qwen runs 2026-11-03).
    """
    left = {i: (float(row[2]), note_elements(row[4])) for i, row in enumerate(rows)}
    score: dict[str, float] = {}
    while True:
        gain: dict[str, float] = {}
        for sigma, elements in left.values():
            for element in elements:
                gain[element] = gain.get(element, 0.0) + sigma
        if not gain:
            break
        best = max(gain.values())
        tied = sorted(e for e in gain if gain[e] >= best * (1 - 1e-9))
        taken = [i for i, (_s, elements) in left.items() if set(tied) & elements]
        for i in taken:
            sigma, elements = left.pop(i)
            for element in set(tied) & elements:
                score[element] = score.get(element, 0.0) + sigma / len(set(tied) & elements)
    if not score:
        return ""
    total = sum(float(r[2]) for r in rows) or 1.0
    top = max(score.values())
    ranked = sorted((e for e in score if score[e] >= share * top), key=lambda e: (-score[e], e))[:4]
    return ", ".join(f"{e} {100.0 * score[e] / total:.0f}%" for e in ranked)


def _reading(rows: list[PeakRow], total: float) -> list[str]:
    likely = likely_elements(rows)
    if likely:
        # The ranking says which elements the peaks point to, strongest first.
        # It is still only a reading of the peaks, and a light element can hide.
        lines = [f"elements most consistent with these peaks (the share of the peak signal each one explains): {likely}"]
        firm = set().union(*(note_elements(r[4]) - tentative_elements(r[4]) for r in rows if UNCHECKED not in r[4]))
        weak = [part.split(" ")[0] for part in likely.split(", ") if part.split(" ")[0] not in firm]
        if any(UNCHECKED in r[4] for r in rows):
            lines.append("the identification check (confirming lines, overlaps) was not applied: the data are not integer counts")
        elif weak:
            lines.append(f"tentative, not identified (no other line of the element confirms it, or another element's line is as near; "
                         f"see the notes): {', '.join(weak)}. Say these are possible, not found")
        return lines
    # Say so when no peak is a real line, or the data rows get read as lines.
    return [f"no X-ray line of any element detected above noise at this exposure (total {_fmt(total)} counts); "
            "a longer exposure is needed to rule elements out"]


def _no_peaks(total: float) -> str:
    if total == 0:
        return ("0 counts: no electrons reached the detector, so a longer exposure will not help. The beam was probably "
                "blanked (unblank_beam, then acquire again) or the detector retracted")
    return (f"no peaks detected above noise at this exposure (total {_fmt(total)} counts); "
            "a longer exposure is needed to rule elements out")


def plot_label(note: str) -> str:
    """A peak's label on the plot: its two nearest candidate lines as element and family ("Ti K / Ba L"), or "" for a
    peak that is no element's line (the zero peak, the window rise, an escape, sum or unidentified peak)."""
    if not note_elements(note):
        return ""
    names: list[str] = []
    for candidate in candidates_of(note).split(","):
        element, _, line = candidate.strip().partition(" ")
        name = f"{element} {line[:1]}".strip()
        if name not in names:
            names.append(name)
    return " / ".join(names[:2])


XRAY = LineDomain(
    applies=lambda ds, axis: axis.units == "eV" and is_xray(ds),
    width_channels=_width_channels,
    name_peaks=_name_peaks,
    reading=_reading,
    no_peaks=_no_peaks,
    label=plot_label,
)


def line_peaks(x: np.ndarray, y: np.ndarray, axis: Axis, step: int = 1) -> list[PeakRow]:
    """The significant peaks of an X-ray spectrum, strongest (net counts) first, each with its candidate lines or artefact note."""
    return _line_peaks(x, y, axis, step, XRAY)


def _composition_png(ds: Dataset, opts: ViewOptions) -> tuple[bytes, str, str]:
    values = _read(ds, (slice(0, ds.shape[0]),))
    figure = Figure(figsize=(6.0, 3.5), dpi=100)
    plot = figure.add_subplot()
    plot.bar(np.arange(values.size), values)
    plot.set_xticks(np.arange(values.size))
    plot.set_xticklabels(ds.attrs["elements"])
    plot.set_xlabel("element")
    plot.set_ylabel("relative intensity")
    figure.tight_layout()
    return _png(figure), f"read [0:{ds.shape[0]}]", _composition_text(ds, opts)[0]


def _composition_text(ds: Dataset, opts: ViewOptions) -> tuple[str, str]:
    values = _read(ds, (slice(0, ds.shape[0]),))
    return "\n".join(f"{element}: {_fmt(float(v))}" for element, v in zip(ds.attrs["elements"], values)), f"read [0:{ds.shape[0]}]"


def _has_elements(ds: Dataset) -> bool:
    elements = ds.attrs.get("elements")
    return ds.ndim == 1 and _real(ds) and isinstance(elements, list) and len(elements) == ds.shape[0] and all(isinstance(e, str) for e in elements)


register_kind(
    line_kind(
        "spectrum", lambda ds: ds.ndim == 1 and _real(ds) and energy_axis(ds.attrs) is not None, lambda ds: energy_axis(ds.attrs),
        "1-D data on a calibrated axis (EDS, EELS, Raman, a diffractogram ...); its significant peaks listed strongest first, "
        "with candidate X-ray lines for an X-ray spectrum",
        domain=XRAY,
    ),
    before="profile",
)
register_kind(Kind("composition", _has_elements, _composition_png, _composition_text, "one value per element"), before="profile")
register_kind(spectrum_image_kind(XRAY), before="stack")
