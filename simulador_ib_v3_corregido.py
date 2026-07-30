"""
Simulador IB v3: reversibilidad orbital, entropía y validación JPL/Horizons.

El programa tiene dos propósitos científicos separados y conectados por la pregunta de
investigación:

1. Medir cuánto preservan Euler explícito, RK4 y Velocity-Verlet la reversibilidad de una
   órbita kepleriana ideal. La propiedad física pertenece a la ecuación; el error observado
   pertenece al integrador, al paso temporal y al redondeo.
2. Medir cómo un modelo de Ehrenfest evoluciona desde un macroestado poco probable hacia
   la región de mayor multiplicidad. La entropía de una realización puede disminuir; la
   tendencia emerge en el conjunto estadístico.

La comparación con JPL/Horizons es una validación externa de un modelo de dos cuerpos,
no una medición experimental directa. Debe distinguirse la discrepancia del modelo físico
(perturbaciones omitidas) del error numérico (dependencia con dt).

Uso reproducible sin interfaz:
    python simulador_ib_v3_corregido.py --batch --output outputs_ib
    python simulador_ib_v3_corregido.py --self-test

Uso con interfaz:
    python simulador_ib_v3_corregido.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Iterable

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover - handled at runtime
    requests = None


# =============================================================================
# CONFIGURACIÓN Y CONSTANTES
# =============================================================================

METHOD_LABELS = {
    "euler": "Euler explícito",
    "rk4": "RK4",
    "verlet": "Velocity-Verlet",
}

MU_PRESETS = {
    "Sol": 132_712_440_041.9394,
    "Tierra": 398_600.435507,
    "Marte": 42_828.375214,
}


@dataclass(frozen=True)
class OrbitConfig:
    """Configuración de un modelo gravitatorio de dos cuerpos."""

    mu: float = 398_600.435507
    r0: tuple[float, float, float] = (7000.0, 0.0, 0.0)
    v0: tuple[float, float, float] = (0.0, 7.546049108, 0.0)
    dt: float = 10.0
    t_total: float = 7200.0
    method: str = "verlet"

    def validate(self) -> None:
        if not math.isfinite(self.mu) or self.mu <= 0:
            raise ValueError("μ debe ser un número positivo.")
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt debe ser un número positivo.")
        if not math.isfinite(self.t_total) or self.t_total <= 0:
            raise ValueError("El tiempo total debe ser positivo.")
        if self.method.lower().strip() not in METHOD_LABELS:
            raise ValueError("El método debe ser euler, rk4 o verlet.")
        r0 = np.asarray(self.r0, dtype=float)
        v0 = np.asarray(self.v0, dtype=float)
        if r0.shape != (3,) or v0.shape != (3,):
            raise ValueError("r0 y v0 deben tener tres componentes.")
        if not np.all(np.isfinite(r0)) or not np.all(np.isfinite(v0)):
            raise ValueError("r0 y v0 deben contener valores finitos.")
        if np.linalg.norm(r0) == 0:
            raise ValueError("La posición inicial no puede ser el vector cero.")


@dataclass(frozen=True)
class EntropyConfig:
    """Configuración del modelo de urnas de Ehrenfest."""

    N: int = 100
    steps: int = 1000
    trials: int = 100
    seed: int = 42
    initial_left: int | None = None

    def validate(self) -> None:
        if self.N <= 0:
            raise ValueError("N debe ser positivo.")
        if self.steps <= 0:
            raise ValueError("El número de pasos debe ser positivo.")
        if self.trials <= 0:
            raise ValueError("El número de ensayos debe ser positivo.")
        left = self.N if self.initial_left is None else self.initial_left
        if not 0 <= left <= self.N:
            raise ValueError("initial_left debe estar entre 0 y N.")


@dataclass(frozen=True)
class HorizonsQuery:
    command: str = "399"
    center: str = "500@10"
    start_time: str = "2025-Jan-01"
    stop_time: str = "2025-Jan-10"
    step_size: str = "1 d"
    ref_plane: str = "ECLIPTIC"
    ref_system: str = "ICRF"
    time_type: str = "TDB"
    out_units: str = "KM-S"


# =============================================================================
# UTILIDADES
# =============================================================================


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_vector(text: str) -> tuple[float, float, float]:
    values = [float(piece.strip()) for piece in text.split(",")]
    if len(values) != 3:
        raise ValueError("El vector debe tener tres componentes separadas por comas.")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("El vector debe contener valores finitos.")
    return tuple(values)  # type: ignore[return-value]


def format_vector(values: Iterable[float]) -> str:
    return ",".join(f"{float(value):.12g}" for value in values)


def save_json(data: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_summary(summary: dict, stem: str, output_dir: str | Path) -> None:
    out = ensure_dir(output_dir)
    pd.DataFrame([summary]).to_csv(out / f"{stem}.csv", index=False)
    save_json(summary, out / f"{stem}.json")


def safe_relative_change(values: pd.Series, initial: float) -> pd.Series:
    scale = abs(initial)
    if scale == 0:
        return values - initial
    return (values - initial) / scale


def build_time_steps(t_total: float, dt: float) -> list[float]:
    """Construye pasos que terminan exactamente en t_total.

    El último paso puede ser menor que dt. La secuencia se conserva para la integración
    inversa, lo que evita un error de duración introducido por round(t_total / dt).
    """
    full_steps = int(math.floor(t_total / dt))
    steps = [dt] * full_steps
    remainder = t_total - full_steps * dt
    tolerance = max(1.0, t_total) * 1e-14
    if remainder > tolerance:
        steps.append(remainder)
    if not steps:
        steps = [t_total]
    return steps


# =============================================================================
# MODELO ORBITAL
# =============================================================================


def acceleration(r: np.ndarray, mu: float) -> np.ndarray:
    radius = float(np.linalg.norm(r))
    if radius == 0:
        raise ValueError("La aceleración gravitatoria es singular en r = 0.")
    return -mu * r / radius**3


def specific_energy(r: np.ndarray, v: np.ndarray, mu: float) -> float:
    return float(0.5 * np.dot(v, v) - mu / np.linalg.norm(r))


def specific_angular_momentum_vector(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.cross(r, v)


def specific_angular_momentum(r: np.ndarray, v: np.ndarray) -> float:
    return float(np.linalg.norm(specific_angular_momentum_vector(r, v)))


def eccentricity_vector(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    h_vec = specific_angular_momentum_vector(r, v)
    return np.cross(v, h_vec) / mu - r / np.linalg.norm(r)


def orbital_elements_from_state(r: np.ndarray, v: np.ndarray, mu: float) -> dict:
    energy = specific_energy(r, v, mu)
    e_vec = eccentricity_vector(r, v, mu)
    eccentricity = float(np.linalg.norm(e_vec))
    semi_major_axis = math.inf if energy >= 0 else -mu / (2.0 * energy)
    period = math.inf if not math.isfinite(semi_major_axis) else 2 * math.pi * math.sqrt(semi_major_axis**3 / mu)
    return {
        "specific_energy": energy,
        "eccentricity": eccentricity,
        "semi_major_axis": semi_major_axis,
        "period": period,
    }


def step_euler(r: np.ndarray, v: np.ndarray, dt: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    a = acceleration(r, mu)
    return r + v * dt, v + a * dt


def step_velocity_verlet(r: np.ndarray, v: np.ndarray, dt: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    a0 = acceleration(r, mu)
    r_new = r + v * dt + 0.5 * a0 * dt**2
    a1 = acceleration(r_new, mu)
    v_new = v + 0.5 * (a0 + a1) * dt
    return r_new, v_new


def state_derivative(state: np.ndarray, mu: float) -> np.ndarray:
    return np.concatenate((state[3:], acceleration(state[:3], mu)))


def step_rk4(r: np.ndarray, v: np.ndarray, dt: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
    state = np.concatenate((r, v))
    k1 = state_derivative(state, mu)
    k2 = state_derivative(state + 0.5 * dt * k1, mu)
    k3 = state_derivative(state + 0.5 * dt * k2, mu)
    k4 = state_derivative(state + dt * k3, mu)
    new_state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return new_state[:3], new_state[3:]


STEPPERS: dict[str, Callable[[np.ndarray, np.ndarray, float, float], tuple[np.ndarray, np.ndarray]]] = {
    "euler": step_euler,
    "rk4": step_rk4,
    "verlet": step_velocity_verlet,
}


def integrate_orbit(config: OrbitConfig, step_sequence: list[float] | None = None) -> pd.DataFrame:
    config.validate()
    method = config.method.lower().strip()
    stepper = STEPPERS[method]
    steps = build_time_steps(config.t_total, config.dt) if step_sequence is None else list(step_sequence)
    if not steps or any(step <= 0 for step in steps):
        raise ValueError("La secuencia de pasos debe contener valores positivos.")

    r = np.asarray(config.r0, dtype=float).copy()
    v = np.asarray(config.v0, dtype=float).copy()
    time = 0.0
    rows: list[dict] = []

    def record() -> None:
        energy = specific_energy(r, v, config.mu)
        h_vec = specific_angular_momentum_vector(r, v)
        e_vec = eccentricity_vector(r, v, config.mu)
        rows.append({
            "t_s": time,
            "x_km": r[0], "y_km": r[1], "z_km": r[2],
            "vx_km_s": v[0], "vy_km_s": v[1], "vz_km_s": v[2],
            "r_norm_km": np.linalg.norm(r),
            "v_norm_km_s": np.linalg.norm(v),
            "specific_energy_km2_s2": energy,
            "hx_km2_s": h_vec[0], "hy_km2_s": h_vec[1], "hz_km2_s": h_vec[2],
            "specific_angular_momentum_km2_s": np.linalg.norm(h_vec),
            "eccentricity": np.linalg.norm(e_vec),
        })

    record()
    for step in steps:
        r, v = stepper(r, v, step, config.mu)
        time += step
        record()

    df = pd.DataFrame(rows)
    energy0 = float(df["specific_energy_km2_s2"].iloc[0])
    h0 = float(df["specific_angular_momentum_km2_s"].iloc[0])
    e0 = float(df["eccentricity"].iloc[0])
    df["rel_energy_drift"] = safe_relative_change(df["specific_energy_km2_s2"], energy0)
    df["rel_h_drift"] = safe_relative_change(df["specific_angular_momentum_km2_s"], h0)
    df["eccentricity_drift"] = df["eccentricity"] - e0
    return df


def reverse_velocity_experiment(config: OrbitConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Integra hacia delante, invierte v y aplica los mismos pasos en orden inverso."""
    config.validate()
    step_sequence = build_time_steps(config.t_total, config.dt)
    forward = integrate_orbit(config, step_sequence)

    r_terminal = forward[["x_km", "y_km", "z_km"]].iloc[-1].to_numpy(float)
    v_terminal = forward[["vx_km_s", "vy_km_s", "vz_km_s"]].iloc[-1].to_numpy(float)
    reverse_config = OrbitConfig(
        mu=config.mu,
        r0=tuple(r_terminal),
        v0=tuple(-v_terminal),
        dt=config.dt,
        t_total=config.t_total,
        method=config.method,
    )
    reverse = integrate_orbit(reverse_config, list(reversed(step_sequence)))

    r0 = np.asarray(config.r0, dtype=float)
    v0 = np.asarray(config.v0, dtype=float)
    r_final = reverse[["x_km", "y_km", "z_km"]].iloc[-1].to_numpy(float)
    v_final = reverse[["vx_km_s", "vy_km_s", "vz_km_s"]].iloc[-1].to_numpy(float)
    r_forward_final = r_terminal
    v_forward_final = v_terminal

    position_return_error = float(np.linalg.norm(r_final - r0))
    velocity_return_error = float(np.linalg.norm(v_final + v0))
    position_scale = float(np.linalg.norm(r0))
    velocity_scale = max(float(np.linalg.norm(v0)), np.finfo(float).tiny)

    summary = {
        "method": config.method.lower().strip(),
        "method_label": METHOD_LABELS[config.method.lower().strip()],
        "mu_km3_s2": config.mu,
        "dt_s": config.dt,
        "t_total_s": config.t_total,
        "n_steps": len(step_sequence),
        "position_return_error_km": position_return_error,
        "velocity_return_error_km_s": velocity_return_error,
        "dimensionless_position_reversibility_error": position_return_error / position_scale,
        "dimensionless_velocity_reversibility_error": velocity_return_error / velocity_scale,
        "max_abs_rel_energy_drift_forward": float(forward["rel_energy_drift"].abs().max()),
        "max_abs_rel_h_drift_forward": float(forward["rel_h_drift"].abs().max()),
        "max_abs_eccentricity_drift_forward": float(forward["eccentricity_drift"].abs().max()),
        "forward_endpoint_radius_km": float(np.linalg.norm(r_forward_final)),
        "forward_endpoint_speed_km_s": float(np.linalg.norm(v_forward_final)),
    }
    return forward, reverse, summary


def normalized_kepler_config(method: str, steps_per_period: int, eccentricity: float = 0.5) -> OrbitConfig:
    if steps_per_period <= 0:
        raise ValueError("steps_per_period debe ser positivo.")
    mu = 1.0
    semi_major_axis = 1.0
    radius_periapsis = semi_major_axis * (1.0 - eccentricity)
    speed_periapsis = math.sqrt(mu * (1.0 + eccentricity) / (semi_major_axis * (1.0 - eccentricity)))
    period = 2.0 * math.pi * math.sqrt(semi_major_axis**3 / mu)
    return OrbitConfig(
        mu=mu,
        r0=(radius_periapsis, 0.0, 0.0),
        v0=(0.0, speed_periapsis, 0.0),
        dt=period / steps_per_period,
        t_total=period,
        method=method,
    )


def run_orbit_method_sweep(
    steps_per_period_values: Iterable[int] = (160, 320, 640),
    eccentricity: float = 0.5,
) -> tuple[pd.DataFrame, dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]]]:
    rows: list[dict] = []
    trajectories: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for method in ("euler", "rk4", "verlet"):
        for steps_per_period in steps_per_period_values:
            config = normalized_kepler_config(method, int(steps_per_period), eccentricity)
            forward, reverse, summary = reverse_velocity_experiment(config)
            r0 = np.asarray(config.r0)
            v0 = np.asarray(config.v0)
            rf = forward[["x_km", "y_km", "z_km"]].iloc[-1].to_numpy(float)
            vf = forward[["vx_km_s", "vy_km_s", "vz_km_s"]].iloc[-1].to_numpy(float)
            summary.update({
                "steps_per_period": int(steps_per_period),
                "dt_over_period": config.dt / config.t_total,
                "dimensionless_orbit_closure_position_error": float(np.linalg.norm(rf - r0) / np.linalg.norm(r0)),
                "dimensionless_orbit_closure_velocity_error": float(np.linalg.norm(vf - v0) / np.linalg.norm(v0)),
            })
            rows.append(summary)
            trajectories[(method, int(steps_per_period))] = (forward, reverse)
    return pd.DataFrame(rows), trajectories


# =============================================================================
# JPL / HORIZONS
# =============================================================================


def normalize_reference_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    ref = df.copy()
    ref.columns = [str(column).strip() for column in ref.columns]
    rename = {
        "x": "x_km", "y": "y_km", "z": "z_km",
        "vx": "vx_km_s", "vy": "vy_km_s", "vz": "vz_km_s",
        "X": "x_km", "Y": "y_km", "Z": "z_km",
        "VX": "vx_km_s", "VY": "vy_km_s", "VZ": "vz_km_s",
    }
    ref = ref.rename(columns=rename)
    if "t_days" in ref.columns and "t_s" not in ref.columns:
        ref["t_s"] = pd.to_numeric(ref["t_days"], errors="coerce") * 86_400.0
    required = ["t_s", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
    missing = [column for column in required if column not in ref.columns]
    if missing:
        raise ValueError(
            "Faltan columnas. Use t_days,x,y,z,vx,vy,vz o "
            "t_s,x_km,y_km,z_km,vx_km_s,vy_km_s,vz_km_s. "
            f"Faltan: {missing}"
        )
    ref = ref[required].copy()
    for column in required:
        ref[column] = pd.to_numeric(ref[column], errors="coerce")
    ref = ref.dropna().sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)
    if ref.empty:
        raise ValueError("El archivo de referencia no contiene filas numéricas válidas.")
    if len(ref) < 2:
        raise ValueError("Se requieren al menos dos vectores de referencia.")
    if not ref["t_s"].is_monotonic_increasing:
        raise ValueError("Los tiempos deben estar ordenados de forma creciente.")
    ref["t_s"] = ref["t_s"] - float(ref["t_s"].iloc[0])
    return ref


def extract_horizons_result_text(payload: dict) -> str:
    if "error" in payload:
        raise ValueError(f"Horizons devolvió un error: {payload['error']}")
    if "result" not in payload:
        raise ValueError("La respuesta JSON no contiene la clave 'result'.")
    return str(payload["result"])


def _parse_float(token: str) -> float | None:
    token = token.strip().replace("D", "E")
    try:
        return float(token)
    except ValueError:
        return None


def parse_horizons_vectors_text(text: str) -> pd.DataFrame:
    """Extrae JD, X, Y, Z, VX, VY y VZ de una respuesta Horizons.

    Se recomienda solicitar CSV_FORMAT=YES y VEC_TABLE=2. El analizador también acepta
    el formato etiquetado tradicional.
    """
    if "$$SOE" not in text or "$$EOE" not in text:
        raise ValueError("No se encontró el bloque $$SOE/$$EOE de Horizons.")
    block = text.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
    lines = [line.strip() for line in block.splitlines() if line.strip()]

    # Formato CSV: JD, fecha textual, X, Y, Z, VX, VY, VZ, ...
    csv_rows: list[list[float]] = []
    for line in lines:
        if "," not in line:
            continue
        parts = next(csv.reader([line], skipinitialspace=True))
        if len(parts) < 8:
            continue
        jd = _parse_float(parts[0])
        if jd is None:
            continue
        numeric_after_date = [_parse_float(token) for token in parts[2:8]]
        if all(value is not None for value in numeric_after_date):
            csv_rows.append([jd] + [float(value) for value in numeric_after_date])
            continue
        # Algunas configuraciones omiten la fecha textual.
        numeric_after_jd = [_parse_float(token) for token in parts[1:7]]
        if all(value is not None for value in numeric_after_jd):
            csv_rows.append([jd] + [float(value) for value in numeric_after_jd])

    if csv_rows:
        raw = pd.DataFrame(
            csv_rows,
            columns=["jd_tdb", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"],
        ).drop_duplicates("jd_tdb")
        raw["t_s"] = (raw["jd_tdb"] - float(raw["jd_tdb"].iloc[0])) * 86_400.0
        return raw[["t_s", "jd_tdb", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]]

    # Formato etiquetado: línea de JD seguida por X/Y/Z y VX/VY/VZ.
    number = r"[-+]?\d+(?:\.\d*)?(?:[EeDd][-+]?\d+)?"
    rows: list[list[float]] = []
    current_jd: float | None = None
    current: dict[str, float] = {}

    def flush() -> None:
        nonlocal current_jd, current
        keys = ("X", "Y", "Z", "VX", "VY", "VZ")
        if current_jd is not None and all(key in current for key in keys):
            rows.append([current_jd] + [current[key] for key in keys])

    for line in lines:
        jd_match = re.match(rf"^\s*({number})\s*=", line)
        if jd_match:
            flush()
            current_jd = float(jd_match.group(1).replace("D", "E"))
            current = {}
        for key in ("X", "Y", "Z", "VX", "VY", "VZ"):
            match = re.search(rf"\b{key}\s*=\s*({number})", line)
            if match:
                current[key] = float(match.group(1).replace("D", "E"))
    flush()

    if not rows:
        raise ValueError("No se pudieron extraer vectores de estado de la respuesta Horizons.")
    raw = pd.DataFrame(
        rows,
        columns=["jd_tdb", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"],
    ).drop_duplicates("jd_tdb")
    raw["t_s"] = (raw["jd_tdb"] - float(raw["jd_tdb"].iloc[0])) * 86_400.0
    return raw[["t_s", "jd_tdb", "x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]]


def fetch_horizons_vectors(query: HorizonsQuery) -> tuple[pd.DataFrame, str, dict]:
    if requests is None:
        raise ImportError("Falta requests. Ejecute: pip install requests")
    url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = {
        "format": "json",
        "COMMAND": f"'{query.command}'",
        "OBJ_DATA": "NO",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": f"'{query.center}'",
        "START_TIME": f"'{query.start_time}'",
        "STOP_TIME": f"'{query.stop_time}'",
        "STEP_SIZE": f"'{query.step_size}'",
        "OUT_UNITS": query.out_units,
        "REF_SYSTEM": query.ref_system,
        "REF_PLANE": query.ref_plane,
        "TIME_TYPE": query.time_type,
        "TIME_DIGITS": "FRACSEC",
        "CSV_FORMAT": "YES",
        "VEC_TABLE": "2",
        "VEC_LABELS": "YES",
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Horizons no devolvió JSON válido.") from exc
    text = extract_horizons_result_text(payload)
    dataframe = parse_horizons_vectors_text(text)
    metadata = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "request_url": response.url,
        "query": asdict(query),
        "signature": payload.get("signature", {}),
        "rows": len(dataframe),
    }
    return dataframe, text, metadata


def compare_with_reference(model_df: pd.DataFrame, reference_df: pd.DataFrame) -> pd.DataFrame:
    ref = normalize_reference_dataframe(reference_df)
    model_start = float(model_df["t_s"].iloc[0])
    model_end = float(model_df["t_s"].iloc[-1])
    ref_start = float(ref["t_s"].iloc[0])
    ref_end = float(ref["t_s"].iloc[-1])
    tolerance = max(1.0, abs(model_end)) * 1e-10
    if ref_start < model_start - tolerance or ref_end > model_end + tolerance:
        raise ValueError(
            "La referencia queda fuera del intervalo integrado. Ajuste T total para cubrir "
            f"0–{ref_end:.6g} s; el modelo cubre 0–{model_end:.6g} s."
        )

    out = ref[["t_s"]].copy()
    state_columns = ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
    model_time = model_df["t_s"].to_numpy(float)
    ref_time = ref["t_s"].to_numpy(float)
    for column in state_columns:
        out[f"ref_{column}"] = ref[column].to_numpy(float)
        out[f"model_{column}"] = np.interp(ref_time, model_time, model_df[column].to_numpy(float))

    position_differences = np.column_stack([
        out[f"model_{axis}_km"] - out[f"ref_{axis}_km"] for axis in ("x", "y", "z")
    ])
    velocity_differences = np.column_stack([
        out[f"model_v{axis}_km_s"] - out[f"ref_v{axis}_km_s"] for axis in ("x", "y", "z")
    ])
    reference_positions = np.column_stack([out[f"ref_{axis}_km"] for axis in ("x", "y", "z")])
    reference_velocities = np.column_stack([out[f"ref_v{axis}_km_s"] for axis in ("x", "y", "z")])
    out["delta_r_km"] = np.linalg.norm(position_differences, axis=1)
    out["delta_v_km_s"] = np.linalg.norm(velocity_differences, axis=1)
    out["relative_delta_r"] = out["delta_r_km"] / np.maximum(np.linalg.norm(reference_positions, axis=1), np.finfo(float).tiny)
    out["relative_delta_v"] = out["delta_v_km_s"] / np.maximum(np.linalg.norm(reference_velocities, axis=1), np.finfo(float).tiny)
    return out


def summarize_reference_comparison(comparison: pd.DataFrame) -> dict:
    return {
        "n_reference_vectors": int(len(comparison)),
        "rmse_delta_r_km": float(np.sqrt(np.mean(comparison["delta_r_km"] ** 2))),
        "mean_delta_r_km": float(comparison["delta_r_km"].mean()),
        "max_delta_r_km": float(comparison["delta_r_km"].max()),
        "endpoint_delta_r_km": float(comparison["delta_r_km"].iloc[-1]),
        "rmse_delta_v_km_s": float(np.sqrt(np.mean(comparison["delta_v_km_s"] ** 2))),
        "mean_delta_v_km_s": float(comparison["delta_v_km_s"].mean()),
        "max_delta_v_km_s": float(comparison["delta_v_km_s"].max()),
        "endpoint_delta_v_km_s": float(comparison["delta_v_km_s"].iloc[-1]),
        "max_relative_delta_r": float(comparison["relative_delta_r"].max()),
        "max_relative_delta_v": float(comparison["relative_delta_v"].max()),
    }


# =============================================================================
# MODELO DE EHRENFEST
# =============================================================================


def log_combination(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def equilibrium_log_probability(N: int, n_left: int) -> float:
    return log_combination(N, n_left) - N * math.log(2.0)


def expected_left_particles(N: int, initial_left: int, steps: np.ndarray | Iterable[int]) -> np.ndarray:
    t = np.asarray(list(steps) if not isinstance(steps, np.ndarray) else steps, dtype=float)
    return N / 2.0 + (initial_left - N / 2.0) * (1.0 - 2.0 / N) ** t


def equilibrium_binomial_distribution(N: int) -> pd.DataFrame:
    n_values = np.arange(N + 1)
    log_probabilities = np.array([equilibrium_log_probability(N, int(n)) for n in n_values])
    probabilities = np.exp(log_probabilities)
    probabilities /= probabilities.sum()
    return pd.DataFrame({"left_particles": n_values, "equilibrium_probability": probabilities})


def run_ehrenfest_trial(config: EntropyConfig, trial_id: int, rng: np.random.Generator) -> pd.DataFrame:
    config.validate()
    initial_left = config.N if config.initial_left is None else config.initial_left
    particles = np.zeros(config.N, dtype=bool)
    particles[:initial_left] = True
    rng.shuffle(particles)
    s_max = log_combination(config.N, config.N // 2)
    rows: list[dict] = []

    for step in range(config.steps + 1):
        n_left = int(particles.sum())
        entropy = log_combination(config.N, n_left)
        rows.append({
            "trial": trial_id,
            "step": step,
            "steps_per_particle": step / config.N,
            "left_particles": n_left,
            "right_particles": config.N - n_left,
            "S_over_kB": entropy,
            "S_over_Smax": entropy / s_max if s_max > 0 else 0.0,
            "log_equilibrium_probability": equilibrium_log_probability(config.N, n_left),
        })
        if step < config.steps:
            selected = int(rng.integers(0, config.N))
            particles[selected] = ~particles[selected]
    return pd.DataFrame(rows)


def run_ehrenfest(config: EntropyConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    config.validate()
    seed_sequence = np.random.SeedSequence(config.seed)
    child_seeds = seed_sequence.spawn(config.trials)
    frames = [
        run_ehrenfest_trial(config, trial, np.random.default_rng(child_seeds[trial]))
        for trial in range(config.trials)
    ]
    trials = pd.concat(frames, ignore_index=True)
    mean = trials.groupby("step", as_index=False).agg(
        mean_left_particles=("left_particles", "mean"),
        std_left_particles=("left_particles", "std"),
        mean_S_over_kB=("S_over_kB", "mean"),
        std_S_over_kB=("S_over_kB", "std"),
        mean_S_over_Smax=("S_over_Smax", "mean"),
    )
    mean["steps_per_particle"] = mean["step"] / config.N
    initial_left = config.N if config.initial_left is None else config.initial_left
    mean["theoretical_mean_left"] = expected_left_particles(config.N, initial_left, mean["step"].to_numpy())
    mean["mean_left_residual"] = mean["mean_left_particles"] - mean["theoretical_mean_left"]

    final = trials[trials["step"] == config.steps]
    returns = trials[(trials["step"] > 0) & (trials["left_particles"] == initial_left)]
    first_return_by_trial = returns.groupby("trial")["step"].min() if not returns.empty else pd.Series(dtype=float)
    burn_in_step = min(config.steps, 5 * config.N)
    post_equilibrium_returns = trials[
        (trials["step"] >= burn_in_step) & (trials["left_particles"] == initial_left)
    ]
    post_return_trials = post_equilibrium_returns["trial"].nunique()
    s_initial = log_combination(config.N, initial_left)
    s_max = log_combination(config.N, config.N // 2)
    log10_p_all_left = -config.N * math.log10(2.0)
    p_all_left = 10.0 ** log10_p_all_left if log10_p_all_left > -308 else 0.0
    equilibrium_sigma = math.sqrt(config.N) / 2.0
    within_one_sigma = np.abs(final["left_particles"] - config.N / 2.0) <= equilibrium_sigma

    summary = {
        "N": config.N,
        "steps": config.steps,
        "steps_per_particle": config.steps / config.N,
        "trials": config.trials,
        "seed": config.seed,
        "initial_left": initial_left,
        "S_initial_over_kB": s_initial,
        "S_max_over_kB": s_max,
        "equilibrium_log10_P_all_left": log10_p_all_left,
        "equilibrium_P_all_left": p_all_left,
        "stationary_mean_recurrence_steps": float(2.0**config.N) if config.N < 1024 else math.inf,
        "mean_final_S_over_kB": float(final["S_over_kB"].mean()),
        "mean_final_S_over_Smax": float(final["S_over_Smax"].mean()),
        "mean_final_left_particles": float(final["left_particles"].mean()),
        "std_final_left_particles": float(final["left_particles"].std(ddof=1)),
        "theoretical_equilibrium_mean_left": config.N / 2.0,
        "theoretical_equilibrium_std_left": equilibrium_sigma,
        "fraction_final_within_one_sigma": float(within_one_sigma.mean()),
        "rmse_ensemble_mean_vs_theory": float(np.sqrt(np.mean(mean["mean_left_residual"] ** 2))),
        "trials_with_any_early_or_late_return": int(first_return_by_trial.size),
        "minimum_observed_return_step": None if first_return_by_trial.empty else int(first_return_by_trial.min()),
        "post_equilibrium_burn_in_step": burn_in_step,
        "trials_with_post_equilibrium_return": int(post_return_trials),
    }
    return trials, mean, summary


def run_entropy_sweep(
    N_values: Iterable[int] = (20, 100, 500),
    trials: int = 200,
    steps_per_particle: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[int, tuple[pd.DataFrame, pd.DataFrame]]]:
    summaries: list[dict] = []
    datasets: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for index, N in enumerate(N_values):
        config = EntropyConfig(N=int(N), steps=int(N) * steps_per_particle, trials=trials, seed=seed + index)
        trial_df, mean_df, summary = run_ehrenfest(config)
        summaries.append(summary)
        datasets[int(N)] = (trial_df, mean_df)
    return pd.DataFrame(summaries), datasets


# =============================================================================
# FIGURAS Y EXPERIMENTO REPRODUCIBLE
# =============================================================================


def save_orbit_sweep_figures(
    summary: pd.DataFrame,
    trajectories: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]],
    output_dir: str | Path,
) -> None:
    out = ensure_dir(output_dir)
    selected_steps = int(summary["steps_per_period"].median())

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    for method in ("euler", "rk4", "verlet"):
        forward, _ = trajectories[(method, selected_steps)]
        ax.plot(forward["x_km"], forward["y_km"], label=METHOD_LABELS[method])
    ax.scatter([0], [0], s=35, label="Centro gravitatorio")
    ax.set_xlabel(r"$x/a$")
    ax.set_ylabel(r"$y/a$")
    ax.set_title(f"Órbita normalizada: {selected_steps} pasos por período")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_1_orbitas_integradores.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
    for method in ("euler", "rk4", "verlet"):
        forward, _ = trajectories[(method, selected_steps)]
        ax.plot(forward["t_s"] / (2 * math.pi), forward["rel_energy_drift"], label=METHOD_LABELS[method])
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"$(E-E_0)/|E_0|$")
    ax.set_title("Deriva relativa de energía")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_2_deriva_energia.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200)
    for method in ("euler", "rk4", "verlet"):
        subset = summary[summary["method"] == method].sort_values("dt_over_period")
        ax.loglog(
            subset["dt_over_period"],
            subset["dimensionless_position_reversibility_error"],
            marker="o",
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel(r"$\Delta t/T$")
    ax.set_ylabel(r"$\epsilon_r$")
    ax.set_title("Error de reversibilidad frente al paso temporal")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_3_convergencia_reversibilidad.png")
    plt.close(fig)


def save_entropy_figures(
    summary: pd.DataFrame,
    datasets: dict[int, tuple[pd.DataFrame, pd.DataFrame]],
    output_dir: str | Path,
) -> None:
    out = ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(7.8, 5.3), dpi=200)
    for N, (_, mean) in datasets.items():
        ax.plot(mean["steps_per_particle"], mean["mean_S_over_Smax"], label=f"N = {N}")
    ax.set_xlabel(r"Pasos por partícula, $t/N$")
    ax.set_ylabel(r"$\langle S\rangle/S_{max}$")
    ax.set_title("Relajación entrópica media")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_4_relajacion_entropica.png")
    plt.close(fig)

    selected_N = max(datasets)
    trials, mean = datasets[selected_N]
    fig, ax = plt.subplots(figsize=(7.8, 5.3), dpi=200)
    ax.plot(mean["steps_per_particle"], mean["mean_left_particles"], label="Media simulada")
    ax.plot(mean["steps_per_particle"], mean["theoretical_mean_left"], linestyle="--", label="Predicción analítica")
    ax.fill_between(
        mean["steps_per_particle"],
        mean["mean_left_particles"] - mean["std_left_particles"],
        mean["mean_left_particles"] + mean["std_left_particles"],
        alpha=0.2,
        label="±1 desviación entre ensayos",
    )
    ax.set_xlabel(r"Pasos por partícula, $t/N$")
    ax.set_ylabel("Partículas a la izquierda")
    ax.set_title(f"Relajación del macroestado para N = {selected_N}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_5_media_ehrenfest_teoria.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 5.3), dpi=200)
    ax.plot(summary["N"], summary["equilibrium_log10_P_all_left"], marker="o")
    ax.set_xlabel("Número de partículas, N")
    ax.set_ylabel(r"$\log_{10} P(n=N)$")
    ax.set_title("Peso de equilibrio del macroestado extremo")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_6_probabilidad_retorno.png")
    plt.close(fig)

    final = trials[trials["step"] == trials["step"].max()]
    theoretical = equilibrium_binomial_distribution(selected_N)
    fig, ax = plt.subplots(figsize=(7.8, 5.3), dpi=200)
    bins = np.arange(final["left_particles"].min() - 0.5, final["left_particles"].max() + 1.5)
    ax.hist(final["left_particles"], bins=bins, density=True, alpha=0.6, label="Ensayos simulados")
    support = theoretical[theoretical["equilibrium_probability"] > 1e-5]
    ax.plot(support["left_particles"], support["equilibrium_probability"], label="Distribución binomial")
    ax.set_xlabel("Partículas a la izquierda")
    ax.set_ylabel("Probabilidad")
    ax.set_title(f"Distribución final y equilibrio teórico, N = {selected_N}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_7_distribucion_final.png")
    plt.close(fig)


def run_ib_batch(output_dir: str | Path) -> dict:
    out = ensure_dir(output_dir)
    orbit_summary, trajectories = run_orbit_method_sweep()
    orbit_summary.to_csv(out / "tabla_orbita_integradores.csv", index=False)
    save_orbit_sweep_figures(orbit_summary, trajectories, out)

    entropy_summary, entropy_datasets = run_entropy_sweep()
    entropy_summary.to_csv(out / "tabla_ehrenfest.csv", index=False)
    for N, (trials, mean) in entropy_datasets.items():
        mean.to_csv(out / f"ehrenfest_media_N{N}.csv", index=False)
        # Se conserva solo una realización completa por N para limitar el tamaño del paquete.
        trials[trials["trial"] == 0].to_csv(out / f"ehrenfest_ensayo_0_N{N}.csv", index=False)
    save_entropy_figures(entropy_summary, entropy_datasets, out)

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "orbit_experiment": {
            "mu": 1.0,
            "semi_major_axis": 1.0,
            "eccentricity": 0.5,
            "steps_per_period": [160, 320, 640],
            "methods": ["euler", "rk4", "verlet"],
        },
        "entropy_experiment": {
            "N_values": [20, 100, 500],
            "trials": 200,
            "steps_per_particle": 10,
            "base_seed": 42,
        },
        "jpl_note": "La fase JPL requiere conexión a internet o un CSV descargado. No se inventan datos externos.",
    }
    save_json(metadata, out / "metadatos_experimento.json")
    return {
        "output_dir": str(out.resolve()),
        "orbit_rows": len(orbit_summary),
        "entropy_rows": len(entropy_summary),
    }


# =============================================================================
# INTERFAZ GRÁFICA Y ANIMACIÓN
# =============================================================================


class MatplotlibPanel:
    def __init__(self, parent: tk.Widget, figsize: tuple[float, float] = (7.0, 5.0)) -> None:
        self.fig = plt.Figure(figsize=figsize, dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def reset(self) -> None:
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)

    def draw(self) -> None:
        self.fig.tight_layout()
        self.canvas.draw_idle()


class SimulationApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Simulador IB v3: reversibilidad orbital y entropía")
        self.geometry("1280x820")
        self.minsize(1050, 700)
        self.output_dir = ensure_dir("outputs_ib")

        self.df_forward: pd.DataFrame | None = None
        self.df_reverse: pd.DataFrame | None = None
        self.df_reference: pd.DataFrame | None = None
        self.df_comparison: pd.DataFrame | None = None
        self.df_entropy: pd.DataFrame | None = None
        self.df_entropy_mean: pd.DataFrame | None = None
        self.orbit_animation_job: str | None = None
        self.entropy_animation_job: str | None = None
        self.orbit_animation_index = 0
        self.entropy_animation_index = 0

        self._build_ui()

    def _build_ui(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self.orbit_tab = ttk.Frame(notebook)
        self.entropy_tab = ttk.Frame(notebook)
        self.batch_tab = ttk.Frame(notebook)
        self.help_tab = ttk.Frame(notebook)
        notebook.add(self.orbit_tab, text="Órbita + JPL")
        notebook.add(self.entropy_tab, text="Entropía")
        notebook.add(self.batch_tab, text="Experimento IB")
        notebook.add(self.help_tab, text="Interpretación")
        self._build_orbit_tab()
        self._build_entropy_tab()
        self._build_batch_tab()
        self._build_help_tab()

    # ------------------------------- ÓRBITA ---------------------------------

    def _build_orbit_tab(self) -> None:
        main = ttk.PanedWindow(self.orbit_tab, orient=tk.HORIZONTAL)
        main.pack(fill="both", expand=True)
        controls = ttk.Frame(main, width=360)
        plots = ttk.Frame(main)
        main.add(controls, weight=0)
        main.add(plots, weight=1)

        parameters = ttk.LabelFrame(controls, text="Parámetros orbitales")
        parameters.pack(fill="x", padx=8, pady=8)
        self.mu_var = tk.StringVar(value=str(MU_PRESETS["Tierra"]))
        self.r0_var = tk.StringVar(value="7000,0,0")
        self.v0_var = tk.StringVar(value="0,7.546049108,0")
        self.dt_var = tk.StringVar(value="10")
        self.t_total_var = tk.StringVar(value="7200")
        self.method_var = tk.StringVar(value="verlet")

        for row, (label, variable) in enumerate([
            ("μ [km³ s⁻²]", self.mu_var),
            ("r₀ [km]", self.r0_var),
            ("v₀ [km s⁻¹]", self.v0_var),
            ("Δt [s]", self.dt_var),
            ("Tiempo total [s]", self.t_total_var),
        ]):
            ttk.Label(parameters, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=3)
            ttk.Entry(parameters, textvariable=variable, width=25).grid(row=row, column=1, sticky="ew", padx=5, pady=3)
        ttk.Label(parameters, text="Método").grid(row=5, column=0, sticky="w", padx=5, pady=3)
        ttk.Combobox(parameters, textvariable=self.method_var, values=list(METHOD_LABELS), state="readonly").grid(
            row=5, column=1, sticky="ew", padx=5, pady=3
        )

        actions = ttk.LabelFrame(controls, text="Acciones")
        actions.pack(fill="x", padx=8, pady=8)
        buttons = [
            ("Ejecutar y probar reversibilidad", self.run_orbit),
            ("Animar / pausar órbita", self.toggle_orbit_animation),
            ("Cargar CSV de Horizons", self.load_reference_csv),
            ("Descargar desde Horizons API", self.open_horizons_window),
            ("Usar primer vector como r₀/v₀", self.use_reference_initial_state),
            ("Comparar modelo con referencia", self.compare_model_reference),
            ("Guardar figuras orbitales", self.save_current_orbit_figures),
        ]
        for text, command in buttons:
            ttk.Button(actions, text=text, command=command).pack(fill="x", padx=5, pady=3)

        self.orbit_status = tk.Text(controls, height=18, wrap="word")
        self.orbit_status.pack(fill="both", expand=True, padx=8, pady=8)

        plot_book = ttk.Notebook(plots)
        plot_book.pack(fill="both", expand=True, padx=8, pady=8)
        trajectory_frame = ttk.Frame(plot_book)
        invariants_frame = ttk.Frame(plot_book)
        comparison_frame = ttk.Frame(plot_book)
        plot_book.add(trajectory_frame, text="Trayectoria / animación")
        plot_book.add(invariants_frame, text="Invariantes")
        plot_book.add(comparison_frame, text="Residual JPL")
        self.orbit_plot = MatplotlibPanel(trajectory_frame)
        self.invariants_plot = MatplotlibPanel(invariants_frame)
        self.comparison_plot = MatplotlibPanel(comparison_frame)

    def get_orbit_config(self) -> OrbitConfig:
        return OrbitConfig(
            mu=float(self.mu_var.get()),
            r0=parse_vector(self.r0_var.get()),
            v0=parse_vector(self.v0_var.get()),
            dt=float(self.dt_var.get()),
            t_total=float(self.t_total_var.get()),
            method=self.method_var.get(),
        )

    def run_orbit(self) -> None:
        try:
            config = self.get_orbit_config()
            self.df_forward, self.df_reverse, summary = reverse_velocity_experiment(config)
            self.df_forward.to_csv(self.output_dir / "orbit_forward.csv", index=False)
            self.df_reverse.to_csv(self.output_dir / "orbit_reverse.csv", index=False)
            save_summary(summary, "orbit_summary", self.output_dir)
            self._update_orbit_plots()
            self._write_orbit_status(
                "Simulación completada.\n\n"
                + self._summary_to_text(summary)
                + "\nLectura: εr mide el retorno tras invertir la velocidad. La deriva de E y h "
                  "diagnostica error numérico; no es entropía."
            )
        except Exception as exc:
            messagebox.showerror("Error orbital", str(exc))

    def _update_orbit_plots(self) -> None:
        if self.df_forward is None or self.df_reverse is None:
            return
        self.orbit_plot.reset()
        ax = self.orbit_plot.ax
        ax.plot(self.df_forward["x_km"], self.df_forward["y_km"], label="Trayectoria directa")
        ax.plot(self.df_reverse["x_km"], self.df_reverse["y_km"], linestyle="--", label="Tras v → −v")
        if self.df_reference is not None:
            ax.plot(self.df_reference["x_km"], self.df_reference["y_km"], linestyle=":", label="Referencia")
        ax.scatter([0], [0], s=45, label="Centro")
        ax.set_xlabel("x [km]")
        ax.set_ylabel("y [km]")
        ax.set_title("Órbita y prueba de inversión temporal")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.orbit_plot.draw()

        self.invariants_plot.reset()
        ax = self.invariants_plot.ax
        ax.plot(self.df_forward["t_s"], self.df_forward["rel_energy_drift"], label="Deriva relativa de E")
        ax.plot(self.df_forward["t_s"], self.df_forward["rel_h_drift"], label="Deriva relativa de h")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("Cambio relativo")
        ax.set_title("Conservación numérica")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.invariants_plot.draw()

    def toggle_orbit_animation(self) -> None:
        if self.orbit_animation_job is not None:
            self.after_cancel(self.orbit_animation_job)
            self.orbit_animation_job = None
            return
        if self.df_forward is None:
            self.run_orbit()
        if self.df_forward is None:
            return
        self.orbit_animation_index = 0
        self._animate_orbit_frame()

    def _animate_orbit_frame(self) -> None:
        if self.df_forward is None:
            return
        index = self.orbit_animation_index
        data = self.df_forward
        self.orbit_plot.reset()
        ax = self.orbit_plot.ax
        ax.plot(data["x_km"], data["y_km"], alpha=0.25, label="Órbita calculada")
        ax.plot(data["x_km"].iloc[: index + 1], data["y_km"].iloc[: index + 1], label="Recorrido")
        ax.scatter([data["x_km"].iloc[index]], [data["y_km"].iloc[index]], s=55, label="Cuerpo")
        ax.scatter([0], [0], s=60, label="Centro")
        ax.set_xlabel("x [km]")
        ax.set_ylabel("y [km]")
        ax.set_title(f"t = {data['t_s'].iloc[index]:.3g} s")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        self.orbit_plot.draw()
        self.orbit_animation_index = (index + max(1, len(data) // 250)) % len(data)
        self.orbit_animation_job = self.after(35, self._animate_orbit_frame)

    def load_reference_csv(self) -> None:
        try:
            filename = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("Todos", "*.*")])
            if not filename:
                return
            self.df_reference = normalize_reference_dataframe(pd.read_csv(filename))
            self.df_reference.to_csv(self.output_dir / "jpl_reference_loaded.csv", index=False)
            self._update_orbit_plots()
            self._write_orbit_status(
                f"Referencia cargada: {filename}\nFilas: {len(self.df_reference)}\n"
                f"Intervalo: 0–{self.df_reference['t_s'].iloc[-1]:.6g} s"
            )
        except Exception as exc:
            messagebox.showerror("Error de CSV", str(exc))

    def open_horizons_window(self) -> None:
        window = tk.Toplevel(self)
        window.title("Consulta de JPL Horizons")
        variables = {
            "command": tk.StringVar(value="399"),
            "center": tk.StringVar(value="500@10"),
            "start": tk.StringVar(value="2025-Jan-01"),
            "stop": tk.StringVar(value="2025-Jan-10"),
            "step": tk.StringVar(value="1 d"),
        }
        ttk.Label(
            window,
            text=("Ejemplo heliocéntrico: COMMAND=399 (Tierra), CENTER=500@10 (Sol). "
                  "En ese caso use μ del Sol. Horizons entrega una referencia computacional, no datos de laboratorio."),
            wraplength=500,
        ).pack(fill="x", padx=12, pady=10)
        form = ttk.Frame(window)
        form.pack(fill="x", padx=12, pady=6)
        for row, (label, key) in enumerate([
            ("COMMAND", "command"), ("CENTER", "center"), ("START_TIME", "start"),
            ("STOP_TIME", "stop"), ("STEP_SIZE", "step"),
        ]):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=4)
            ttk.Entry(form, textvariable=variables[key], width=35).grid(row=row, column=1, padx=5, pady=4)

        def fetch() -> None:
            try:
                query = HorizonsQuery(
                    command=variables["command"].get(),
                    center=variables["center"].get(),
                    start_time=variables["start"].get(),
                    stop_time=variables["stop"].get(),
                    step_size=variables["step"].get(),
                )
                dataframe, raw, metadata = fetch_horizons_vectors(query)
                self.df_reference = dataframe.drop(columns=["jd_tdb"], errors="ignore")
                dataframe.to_csv(self.output_dir / "jpl_reference_downloaded.csv", index=False)
                (self.output_dir / "jpl_raw_response.txt").write_text(raw, encoding="utf-8")
                save_json(metadata, self.output_dir / "jpl_query_metadata.json")
                self._update_orbit_plots()
                self._write_orbit_status(
                    f"Horizons descargado: {len(dataframe)} vectores.\n"
                    "Se guardaron el CSV, la respuesta original y los metadatos de la consulta."
                )
                window.destroy()
            except Exception as exc:
                messagebox.showerror("Error de Horizons", str(exc))

        ttk.Button(window, text="Descargar y registrar metadatos", command=fetch).pack(pady=12)

    def use_reference_initial_state(self) -> None:
        try:
            if self.df_reference is None or self.df_reference.empty:
                raise ValueError("Primero cargue o descargue una referencia.")
            first = self.df_reference.iloc[0]
            self.r0_var.set(format_vector([first["x_km"], first["y_km"], first["z_km"]]))
            self.v0_var.set(format_vector([first["vx_km_s"], first["vy_km_s"], first["vz_km_s"]]))
            self.t_total_var.set(f"{float(self.df_reference['t_s'].iloc[-1]):.12g}")
            self._write_orbit_status(
                "Condición inicial copiada. Verifique μ: debe pertenecer al cuerpo indicado por CENTER, "
                "no al objeto indicado por COMMAND."
            )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def compare_model_reference(self) -> None:
        try:
            if self.df_reference is None:
                raise ValueError("Primero cargue o descargue una referencia.")
            config = self.get_orbit_config()
            self.df_forward, self.df_reverse, orbit_summary = reverse_velocity_experiment(config)
            self.df_comparison = compare_with_reference(self.df_forward, self.df_reference)
            comparison_summary = summarize_reference_comparison(self.df_comparison)
            self.df_comparison.to_csv(self.output_dir / "orbit_jpl_comparison.csv", index=False)
            save_summary(comparison_summary, "orbit_jpl_comparison_summary", self.output_dir)
            self._update_orbit_plots()
            self._update_comparison_plot()
            self._write_orbit_status(
                "Comparación completada.\n\n"
                + self._summary_to_text(comparison_summary)
                + "\nRepita con Δt/2. Si el residual JPL casi no cambia, domina la simplificación física; "
                  "si disminuye claramente, el error numérico aún es relevante."
            )
        except Exception as exc:
            messagebox.showerror("Error de comparación", str(exc))

    def _update_comparison_plot(self) -> None:
        if self.df_comparison is None:
            return
        self.comparison_plot.reset()
        ax = self.comparison_plot.ax
        ax.plot(self.df_comparison["t_s"], self.df_comparison["delta_r_km"], label="Δr")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("Residual de posición [km]")
        ax.set_title("Modelo de dos cuerpos frente a referencia")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.comparison_plot.draw()

    def save_current_orbit_figures(self) -> None:
        try:
            if self.df_forward is None or self.df_reverse is None:
                raise ValueError("Ejecute primero la órbita.")
            fig, ax = plt.subplots(figsize=(7, 7), dpi=200)
            ax.plot(self.df_forward["x_km"], self.df_forward["y_km"], label="Directa")
            ax.plot(self.df_reverse["x_km"], self.df_reverse["y_km"], linestyle="--", label="Invertida")
            if self.df_reference is not None:
                ax.plot(self.df_reference["x_km"], self.df_reference["y_km"], linestyle=":", label="Referencia")
            ax.scatter([0], [0], label="Centro")
            ax.set_xlabel("x [km]")
            ax.set_ylabel("y [km]")
            ax.axis("equal")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(self.output_dir / "fig_orbita_actual.png")
            plt.close(fig)
            messagebox.showinfo("Guardado", f"Figura guardada en {self.output_dir.resolve()}")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # ------------------------------ ENTROPÍA --------------------------------

    def _build_entropy_tab(self) -> None:
        main = ttk.PanedWindow(self.entropy_tab, orient=tk.HORIZONTAL)
        main.pack(fill="both", expand=True)
        controls = ttk.Frame(main, width=340)
        plots = ttk.Frame(main)
        main.add(controls, weight=0)
        main.add(plots, weight=1)

        parameters = ttk.LabelFrame(controls, text="Parámetros de Ehrenfest")
        parameters.pack(fill="x", padx=8, pady=8)
        self.N_var = tk.StringVar(value="100")
        self.steps_var = tk.StringVar(value="1000")
        self.trials_var = tk.StringVar(value="100")
        self.seed_var = tk.StringVar(value="42")
        for row, (label, variable) in enumerate([
            ("N", self.N_var), ("Pasos", self.steps_var), ("Ensayos", self.trials_var), ("Semilla", self.seed_var),
        ]):
            ttk.Label(parameters, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=3)
            ttk.Entry(parameters, textvariable=variable, width=24).grid(row=row, column=1, padx=5, pady=3)

        actions = ttk.LabelFrame(controls, text="Acciones")
        actions.pack(fill="x", padx=8, pady=8)
        ttk.Button(actions, text="Ejecutar conjunto estadístico", command=self.run_entropy).pack(fill="x", padx=5, pady=3)
        ttk.Button(actions, text="Animar / pausar un ensayo", command=self.toggle_entropy_animation).pack(fill="x", padx=5, pady=3)
        ttk.Button(actions, text="Guardar figuras entrópicas", command=self.save_current_entropy_figures).pack(fill="x", padx=5, pady=3)
        self.entropy_status = tk.Text(controls, height=22, wrap="word")
        self.entropy_status.pack(fill="both", expand=True, padx=8, pady=8)

        plot_book = ttk.Notebook(plots)
        plot_book.pack(fill="both", expand=True, padx=8, pady=8)
        trial_frame = ttk.Frame(plot_book)
        mean_frame = ttk.Frame(plot_book)
        distribution_frame = ttk.Frame(plot_book)
        plot_book.add(trial_frame, text="Ensayo / animación")
        plot_book.add(mean_frame, text="Media y teoría")
        plot_book.add(distribution_frame, text="Distribución final")
        self.entropy_trial_plot = MatplotlibPanel(trial_frame)
        self.entropy_mean_plot = MatplotlibPanel(mean_frame)
        self.entropy_distribution_plot = MatplotlibPanel(distribution_frame)

    def get_entropy_config(self) -> EntropyConfig:
        return EntropyConfig(
            N=int(self.N_var.get()),
            steps=int(self.steps_var.get()),
            trials=int(self.trials_var.get()),
            seed=int(self.seed_var.get()),
        )

    def run_entropy(self) -> None:
        try:
            config = self.get_entropy_config()
            self.df_entropy, self.df_entropy_mean, summary = run_ehrenfest(config)
            self.df_entropy.to_csv(self.output_dir / "entropy_trials.csv", index=False)
            self.df_entropy_mean.to_csv(self.output_dir / "entropy_mean.csv", index=False)
            save_summary(summary, "entropy_summary", self.output_dir)
            self._update_entropy_plots()
            self.entropy_status.delete("1.0", "end")
            self.entropy_status.insert(
                "end",
                "Conjunto estadístico completado.\n\n"
                + self._summary_to_text(summary)
                + "\nLectura: una curva individual fluctúa; la media se contrasta con la predicción "
                  "analítica. P(n=N)=2⁻ᴺ es el peso del estado extremo en equilibrio, no la "
                  "probabilidad de regresar en cualquier paso concreto."
            )
        except Exception as exc:
            messagebox.showerror("Error entrópico", str(exc))

    def _update_entropy_plots(self) -> None:
        if self.df_entropy is None or self.df_entropy_mean is None:
            return
        trial = self.df_entropy[self.df_entropy["trial"] == 0]
        self.entropy_trial_plot.reset()
        ax = self.entropy_trial_plot.ax
        ax.plot(trial["steps_per_particle"], trial["S_over_Smax"], label="Ensayo 0")
        ax.set_xlabel("Pasos por partícula, t/N")
        ax.set_ylabel("S/Smax")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title("Fluctuaciones de una realización")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.entropy_trial_plot.draw()

        self.entropy_mean_plot.reset()
        ax = self.entropy_mean_plot.ax
        ax.plot(self.df_entropy_mean["steps_per_particle"], self.df_entropy_mean["mean_left_particles"], label="Media simulada")
        ax.plot(self.df_entropy_mean["steps_per_particle"], self.df_entropy_mean["theoretical_mean_left"], linestyle="--", label="Predicción analítica")
        ax.set_xlabel("Pasos por partícula, t/N")
        ax.set_ylabel("Partículas a la izquierda")
        ax.set_title("Relajación del macroestado")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.entropy_mean_plot.draw()

        self.entropy_distribution_plot.reset()
        ax = self.entropy_distribution_plot.ax
        final = self.df_entropy[self.df_entropy["step"] == self.df_entropy["step"].max()]
        bins = np.arange(final["left_particles"].min() - 0.5, final["left_particles"].max() + 1.5)
        ax.hist(final["left_particles"], bins=bins, density=True, alpha=0.6, label="Simulación")
        theory = equilibrium_binomial_distribution(int(self.N_var.get()))
        support = theory[theory["equilibrium_probability"] > 1e-5]
        ax.plot(support["left_particles"], support["equilibrium_probability"], label="Binomial teórica")
        ax.set_xlabel("Partículas a la izquierda")
        ax.set_ylabel("Probabilidad")
        ax.set_title("Distribución al tiempo final")
        ax.grid(True, alpha=0.3)
        ax.legend()
        self.entropy_distribution_plot.draw()

    def toggle_entropy_animation(self) -> None:
        if self.entropy_animation_job is not None:
            self.after_cancel(self.entropy_animation_job)
            self.entropy_animation_job = None
            return
        if self.df_entropy is None:
            self.run_entropy()
        if self.df_entropy is None:
            return
        self.entropy_animation_index = 0
        self._animate_entropy_frame()

    def _animate_entropy_frame(self) -> None:
        if self.df_entropy is None:
            return
        trial = self.df_entropy[self.df_entropy["trial"] == 0].reset_index(drop=True)
        index = self.entropy_animation_index
        row = trial.iloc[index]
        self.entropy_trial_plot.reset()
        ax = self.entropy_trial_plot.ax
        ax.bar(["Izquierda", "Derecha"], [row["left_particles"], row["right_particles"]])
        ax.set_ylim(0, int(self.N_var.get()))
        ax.set_ylabel("Número de partículas")
        ax.set_title(f"Paso {int(row['step'])}; S/Smax = {row['S_over_Smax']:.3f}")
        ax.grid(True, axis="y", alpha=0.3)
        self.entropy_trial_plot.draw()
        self.entropy_animation_index = (index + max(1, len(trial) // 300)) % len(trial)
        self.entropy_animation_job = self.after(45, self._animate_entropy_frame)

    def save_current_entropy_figures(self) -> None:
        try:
            if self.df_entropy is None or self.df_entropy_mean is None:
                raise ValueError("Ejecute primero la simulación entrópica.")
            fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
            ax.plot(self.df_entropy_mean["steps_per_particle"], self.df_entropy_mean["mean_S_over_Smax"])
            ax.set_xlabel("Pasos por partícula, t/N")
            ax.set_ylabel("Media de S/Smax")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(self.output_dir / "fig_entropia_actual.png")
            plt.close(fig)
            messagebox.showinfo("Guardado", f"Figura guardada en {self.output_dir.resolve()}")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # -------------------------- EXPERIMENTO IB -------------------------------

    def _build_batch_tab(self) -> None:
        frame = ttk.Frame(self.batch_tab)
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        ttk.Label(
            frame,
            text="Experimento reproducible usado por la monografía",
            font=("TkDefaultFont", 14, "bold"),
        ).pack(anchor="w", pady=(0, 10))
        ttk.Label(
            frame,
            text=(
                "Ejecuta los tres integradores con 160, 320 y 640 pasos por período, y el modelo de "
                "Ehrenfest para N = 20, 100 y 500 con 200 ensayos. Exporta tablas, figuras y metadatos. "
                "La fase JPL se ejecuta por separado porque requiere internet o un CSV descargado."
            ),
            wraplength=850,
            justify="left",
        ).pack(anchor="w", pady=10)
        ttk.Button(frame, text="Generar todas las evidencias de la monografía", command=self.run_batch_from_gui).pack(anchor="w", pady=10)
        self.batch_status = tk.Text(frame, height=20, wrap="word")
        self.batch_status.pack(fill="both", expand=True, pady=10)

    def run_batch_from_gui(self) -> None:
        try:
            result = run_ib_batch(self.output_dir)
            self.batch_status.delete("1.0", "end")
            self.batch_status.insert("end", self._summary_to_text(result))
            messagebox.showinfo("Experimento completado", f"Salidas en {self.output_dir.resolve()}")
        except Exception as exc:
            messagebox.showerror("Error del experimento", str(exc))

    # ------------------------------ AYUDA ------------------------------------

    def _build_help_tab(self) -> None:
        text = tk.Text(self.help_tab, wrap="word")
        text.pack(fill="both", expand=True, padx=12, pady=12)
        text.insert(
            "1.0",
            """INTERPRETACIÓN CIENTÍFICA

1. Euler explícito es de primer orden, no simpléctico y no temporalmente simétrico. Se incluye como control negativo: puede crear una espiral y una flecha temporal numérica que no pertenece a la gravitación ideal.

2. RK4 es de cuarto orden y suele producir errores pequeños para Δt reducido, pero el método estándar no es exactamente temporalmente simétrico ni simpléctico. Un buen retorno con RK4 demuestra precisión, no preservación estructural exacta.

3. Velocity-Verlet es de segundo orden, simpléctico y simétrico para aceleraciones que dependen de la posición. Su energía puede oscilar sin deriva secular importante y su prueba de ida y vuelta puede acercarse al límite de redondeo.

4. En Ehrenfest, S/kB = ln C(N,n). Una realización puede mostrar disminuciones locales de entropía. La evidencia principal es la media de muchos ensayos, la concordancia con E[n(t)] y la distribución binomial de equilibrio.

5. P(n=N)=2^-N es el peso de equilibrio del macroestado extremo. No significa que cada paso tenga esa probabilidad de retorno. El proceso alterna la paridad de n; por eso el tiempo y la recurrencia deben interpretarse estadísticamente.

6. JPL/Horizons es una efeméride numérica de alta precisión. Para usarla como validación: registre COMMAND, CENTER, fechas, paso, plano, sistema, escala temporal y μ. Use el primer vector como condición inicial. Repita con Δt y Δt/2. Si el residual frente a JPL permanece casi igual, dominan las perturbaciones omitidas; si cae, domina el error de integración.

7. No llame “experimento” a la comparación JPL como si fuera una medición de laboratorio. En la monografía conviene describirla como investigación computacional basada en datos secundarios o validación externa.
""",
        )
        text.config(state="disabled")

    @staticmethod
    def _summary_to_text(summary: dict) -> str:
        return "\n".join(f"{key}: {value}" for key, value in summary.items()) + "\n"

    def _write_orbit_status(self, message: str) -> None:
        self.orbit_status.delete("1.0", "end")
        self.orbit_status.insert("end", message)


# =============================================================================
# PRUEBAS AUTOMÁTICAS Y ENTRADA
# =============================================================================


def self_test() -> None:
    # 1. Propiedad estructural de Velocity-Verlet en una órbita normalizada.
    config = normalized_kepler_config("verlet", 640)
    _, _, summary = reverse_velocity_experiment(config)
    assert summary["dimensionless_position_reversibility_error"] < 1e-10
    assert summary["max_abs_rel_h_drift_forward"] < 1e-12

    # 2. El error de RK4 disminuye al refinar el paso.
    coarse = reverse_velocity_experiment(normalized_kepler_config("rk4", 160))[2]
    fine = reverse_velocity_experiment(normalized_kepler_config("rk4", 320))[2]
    assert fine["max_abs_rel_energy_drift_forward"] < coarse["max_abs_rel_energy_drift_forward"]

    # 3. La media de Ehrenfest concuerda con la solución analítica.
    _, _, entropy_summary = run_ehrenfest(EntropyConfig(N=40, steps=400, trials=400, seed=7))
    assert entropy_summary["rmse_ensemble_mean_vs_theory"] < 1.0

    # 4. Analizador CSV de Horizons con una muestra mínima sintética.
    sample = """header\n$$SOE\n2451545.0, A.D. 2000-Jan-01 12:00:00.0000, 1, 2, 3, 4, 5, 6,\n2451546.0, A.D. 2000-Jan-02 12:00:00.0000, 2, 3, 4, 5, 6, 7,\n$$EOE\nfooter"""
    parsed = parse_horizons_vectors_text(sample)
    assert len(parsed) == 2 and parsed["t_s"].iloc[-1] == 86_400.0
    print("Todas las pruebas automáticas se completaron correctamente.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulador IB de reversibilidad orbital y entropía")
    parser.add_argument("--batch", action="store_true", help="Genera tablas y figuras reproducibles sin abrir la interfaz")
    parser.add_argument("--self-test", action="store_true", help="Ejecuta pruebas automáticas del núcleo numérico")
    parser.add_argument("--output", default="outputs_ib", help="Carpeta de salida para --batch")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.batch:
        result = run_ib_batch(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    app = SimulationApp()
    app.mainloop()


if __name__ == "__main__":
    main()
