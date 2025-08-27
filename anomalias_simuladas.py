
"""
anomalias_simuladas.py
Utilidades para simular anomalías en series temporales (escaladas o en valores reales)
y evaluar detectores basados en residuo.

"""
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np

try:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
except Exception:
    confusion_matrix = None
    precision_recall_fscore_support = None


@dataclass
class AnomalySpec:
    """Especificación de una anomalía a inyectar."""
    kind: str                 # 'spike', 'shift', 'drift', 'stuck', 'saturation', 'noise_burst', 'missing'
    start: int                # índice (en la serie base) donde inicia
    duration: int = 1         # duración en puntos (>=1). Para spike puede ser 1
    magnitude_sigma: float = 3.0  # magnitud expresada en múltiplos de sigma de la serie (o del train)
    direction: Optional[int] = None  # +1 o -1 si aplica (spike/shift/drift). Si None se elige aleatorio
    extra: Optional[dict] = None     # parámetros extra por tipo


def robust_sigma(x: np.ndarray) -> float:
    """Estimación robusta de sigma usando MAD (Mediana(|x - mediana(x)|)) * 1.4826."""
    x = np.asarray(x).ravel()
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:
        # fallback a std si MAD=0 (poco probable en series reales)
        return float(np.std(x))
    return float(1.4826 * mad)


def _ensure_1d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:,0]
    return a.ravel()


def inject_anomalies_full_sequence(
    series: np.ndarray,
    specs: List[AnomalySpec],
    sigma: Optional[float] = None,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inyecta anomalías directamente sobre la serie base (1D) y devuelve:
      - serie_mutada (1D)
      - mask (bool 1D) con True en los índices alterados (afectados por anomalía)
    Si la serie está escalada en [0,1], puedes usar clip_min=0, clip_max=1 para emular saturación.
    """
    s = _ensure_1d(series).copy()
    n = len(s)
    mask = np.zeros(n, dtype=bool)
    if sigma is None:
        sigma = robust_sigma(s)

    for sp in specs:
        start = max(0, min(n-1, sp.start))
        end = max(start, min(n, start + max(1, sp.duration)))
        seg = slice(start, end)
        mask[seg] = True

        dir_ = sp.direction
        if dir_ is None and sp.kind in ("spike", "shift", "drift"):
            dir_ = np.random.choice([-1, 1])

        if sp.kind == "spike":
            # añadir un impulso en el primer punto del segmento
            s[start] = s[start] + dir_ * sp.magnitude_sigma * sigma

        elif sp.kind == "shift":
            # desplazamiento constante en todo el segmento
            s[seg] = s[seg] + dir_ * sp.magnitude_sigma * sigma

        elif sp.kind == "drift":
            # rampa lineal a lo largo del segmento
            length = end - start
            ramp = np.linspace(0, dir_ * sp.magnitude_sigma * sigma, length)
            s[seg] = s[seg] + ramp

        elif sp.kind == "stuck":
            # quedarse "pegado" a un valor
            mode = (sp.extra or {}).get("mode", "last")  # 'last' | 'mean' | 'random'
            if mode == "last":
                val = s[start-1] if start > 0 else s[start]
            elif mode == "mean":
                val = float(np.mean(s[max(0, start-50):start])) if start>0 else s[start]
            else:  # random
                val = float(np.random.uniform(np.min(s), np.max(s)))
            s[seg] = val

        elif sp.kind == "saturation":
            # saturación al mínimo o máximo
            bound = (sp.extra or {}).get("bound", "max")  # 'min' | 'max'
            val = clip_max if bound == "max" else clip_min
            if val is None:
                # si no se han pasado límites, usa el percentil 99.5/0.5 como proxy
                if bound == "max":
                    val = float(np.quantile(s, 0.995))
                else:
                    val = float(np.quantile(s, 0.005))
            s[seg] = val

        elif sp.kind == "noise_burst":
            # añadir ruido gaussiano intenso
            factor = float((sp.extra or {}).get("factor", 5.0))  # multiplicador de sigma del ruido
            noise = np.random.normal(0.0, factor * sigma, end - start)
            s[seg] = s[seg] + noise

        elif sp.kind == "missing":
            # datos perdidos -> rellenamos con forward/backward para mantener forma,
            # pero marcamos en máscara. Para evaluación visual, esto crea "planicies".
            fill = (sp.extra or {}).get("fill", "ffill")  # 'ffill'|'bfill'|'zero'
            s[seg] = np.nan
            if fill == "ffill":
                for t in range(start, end):
                    s[t] = s[t-1] if t>0 else s[t]
            elif fill == "bfill":
                for t in range(end-1, start-1, -1):
                    s[t] = s[t+1] if t < n-1 else s[t]
            else:
                s[seg] = 0.0

        else:
            # tipo no reconocido: no hacer nada, pero mantener máscara
            pass

    if clip_min is not None or clip_max is not None:
        s = np.clip(s, clip_min if clip_min is not None else -np.inf,
                       clip_max if clip_max is not None else np.inf)
    return s, mask


def random_specs(
    n_points: int,
    n_events: int = 12,
    rng: Optional[np.random.Generator] = None,
    p_kinds: Optional[Dict[str, float]] = None
) -> List[AnomalySpec]:
    """
    Genera una lista de AnomalySpec aleatoria con tipos variados.
    n_events es el número total de eventos a inyectar.
    """
    if rng is None:
        rng = np.random.default_rng()
    kinds = ["spike", "shift", "drift", "stuck", "saturation", "noise_burst", "missing"]
    if p_kinds is None:
        p = np.array([0.2, 0.2, 0.15, 0.15, 0.1, 0.15, 0.05])
    else:
        # normalizar
        keys = list(p_kinds.keys())
        p = np.array([p_kinds[k] for k in keys], dtype=float)
        p = p / p.sum()
        kinds = keys

    specs: List[AnomalySpec] = []
    for _ in range(n_events):
        kind = rng.choice(kinds, p=p)
        start = int(rng.integers(0, max(1, n_points-10)))
        if kind == "spike":
            duration = 1
            mag = float(rng.uniform(2.0, 6.0))
            direction = int(rng.choice([-1, 1]))
            specs.append(AnomalySpec(kind, start, duration, mag, direction))
        elif kind in ("shift", "drift", "stuck", "saturation", "noise_burst", "missing"):
            duration = int(rng.integers(5, min(60, max(6, n_points//10))))  # entre 5 y 60 pasos
            mag = float(rng.uniform(1.5, 4.0))
            direction = int(rng.choice([-1, 1])) if kind in ("shift", "drift") else None
            extra = {}
            if kind == "stuck":
                extra["mode"] = rng.choice(["last","mean","random"])
            if kind == "saturation":
                extra["bound"] = rng.choice(["min","max"])
            if kind == "noise_burst":
                extra["factor"] = float(rng.uniform(3.0, 8.0))
            if kind == "missing":
                extra["fill"] = rng.choice(["ffill","bfill","zero"])
            specs.append(AnomalySpec(kind, start, duration, mag, direction, extra))
        else:
            continue
    # ordenar por inicio para legibilidad
    specs.sort(key=lambda s: s.start)
    return specs


def create_sequences_1d(series_1d: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Crea pares (X, y) deslizantes para predicción a 1 paso. X shape: (n, window, 1)"""
    s = _ensure_1d(series_1d)
    X, y = [], []
    for i in range(window, len(s)):
        X.append(s[i-window:i])
        y.append(s[i])
    X = np.array(X).reshape(-1, window, 1)
    y = np.array(y).reshape(-1, 1)
    return X, y


def align_mask_to_targets(mask_series: np.ndarray, window: int) -> np.ndarray:
    """
    Una máscara definida sobre la serie base (longitud N) debe alinearse con los objetivos y (longitud N-window).
    Simplemente 'corre' la máscara window pasos.
    """
    m = np.asarray(mask_series).astype(bool).ravel()
    if len(m) <= window:
        return np.zeros(0, dtype=bool)
    return m[window:]


def detect_from_residuals(residuals: np.ndarray, method: str = "mad", k: float = 5.0):
    """
    Dado un vector de residuos (p.ej., |y - y_hat|), genera una máscara de anomalía.
    method: 'mad' (mediana + k*MAD), 'std' (media + k*std), 'iqr' (Q3 + k*IQR)
    Devuelve: mask(bool), threshold(float)
    """
    r = np.asarray(residuals).ravel()
    if method == "mad":
        med = np.median(r)
        mad = np.median(np.abs(r - med))
        sigma_mad = 1.4826 * mad
        thr = med + k * sigma_mad
    elif method == "std":
        mu = float(np.mean(r))
        sd = float(np.std(r))
        thr = mu + k * sd
    else:  # iqr
        q1, q3 = np.quantile(r, [0.25, 0.75])
        iqr = q3 - q1
        thr = q3 + k * iqr
    mask = r > thr
    return mask, float(thr)


def mask_to_segments(mask: np.ndarray) -> List[Tuple[int,int]]:
    """Convierte una máscara booleana en segmentos (start, end_inclusive)."""
    m = np.asarray(mask).astype(bool).ravel()
    segs = []
    if m.size == 0:
        return segs
    in_seg = False
    start = 0
    for i, v in enumerate(m):
        if v and not in_seg:
            in_seg = True
            start = i
        elif not v and in_seg:
            in_seg = False
            segs.append((start, i-1))
    if in_seg:
        segs.append((start, len(m)-1))
    return segs


def event_level_eval(pred_mask: np.ndarray, true_mask: np.ndarray, tol: int = 0) -> Dict[str, float]:
    """
    Evalúa a nivel evento: un evento verdadero cuenta como detectado si existe algún punto
    predicho como anómalo dentro del segmento +/- tol.
    Devuelve dict con: precision_event, recall_event, f1_event, n_true, n_pred, tp_events, fp_events, fn_events
    """
    pred_mask = np.asarray(pred_mask).astype(bool).ravel()
    true_mask = np.asarray(true_mask).astype(bool).ravel()
    pred_segs = mask_to_segments(pred_mask)
    true_segs = mask_to_segments(true_mask)

    tp = 0
    matched_pred = set()
    for (ts, te) in true_segs:
        detected = False
        for j, (ps, pe) in enumerate(pred_segs):
            # overlap con tolerancia
            if (pe + tol) >= ts and (ps - tol) <= te:
                detected = True
                matched_pred.add(j)
                break
        if detected:
            tp += 1
    fp = len(pred_segs) - len(matched_pred)
    fn = len(true_segs) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision_event": precision,
        "recall_event": recall,
        "f1_event": f1,
        "n_true_events": len(true_segs),
        "n_pred_events": len(pred_segs),
        "tp_events": tp,
        "fp_events": fp,
        "fn_events": fn,
    }


def event_latency_by_spec(specs: List[AnomalySpec], pred_mask: np.ndarray) -> Dict[str, float]:
    """
    Calcula latencia media de detección por tipo de anomalía:
    para cada spec, busca el primer índice detectado dentro de su segmento.
    Devuelve dict: {kind_mean_latency: valor_en_puntos}
    """
    pred_mask = np.asarray(pred_mask).astype(bool).ravel()
    metrics: Dict[str, list] = {}
    for sp in specs:
        start, end = sp.start, sp.start + max(1, sp.duration) - 1
        seg = pred_mask[start:end+1] if end+1 <= pred_mask.size else pred_mask[start:]
        first = np.argmax(seg) if seg.any() else None
        k = f"{sp.kind}_latency"
        if k not in metrics:
            metrics[k] = []
        if first is not None and seg.any():
            metrics[k].append(int(first))
    # medias
    return {k: (float(np.mean(v)) if len(v)>0 else float('nan')) for k, v in metrics.items()}


def per_type_event_hit_rate(specs: List[AnomalySpec], pred_mask: np.ndarray) -> Dict[str, float]:
    """Porcentaje de eventos detectados por tipo de anomalía."""
    pred_mask = np.asarray(pred_mask).astype(bool).ravel()
    counts: Dict[str, int] = {}
    hits: Dict[str, int] = {}
    for sp in specs:
        counts[sp.kind] = counts.get(sp.kind, 0) + 1
        start, end = sp.start, sp.start + max(1, sp.duration) - 1
        seg = pred_mask[start:end+1] if end+1 <= pred_mask.size else pred_mask[start:]
        if seg.any():
            hits[sp.kind] = hits.get(sp.kind, 0) + 1
    return {k: (hits.get(k, 0) / v) for k, v in counts.items()}


def pipeline_full_sequence(
    test_series_1d: np.ndarray,
    window: int,
    model_predict_fn,
    n_events: int = 12,
    rng_seed: Optional[int] = 42,
    threshold_method: str = "mad",
    k: float = 5.0,
    clip_min: Optional[float] = 0.0,
    clip_max: Optional[float] = 1.0,
):
    """
    Pipeline de fin a fin:
      1) Generar specs aleatorias
      2) Inyectar anomalías en la serie de test
      3) Recrear secuencias (X_anom, y_anom)
      4) Predecir, calcular residuos y detectar (máscara + umbral)
      5) Métricas a nivel punto y evento, además de detección por tipo
    model_predict_fn: función que reciba X (n, window, 1) y devuelva y_hat (n, 1)
    Devuelve dict con resultados y objetos intermedios
    """
    rng = np.random.default_rng(rng_seed)
    specs = random_specs(len(test_series_1d), n_events=n_events, rng=rng)
    s_mut, mask_series = inject_anomalies_full_sequence(
        test_series_1d, specs, sigma=None, clip_min=clip_min, clip_max=clip_max
    )
    X_anom, y_anom = create_sequences_1d(s_mut, window)
    y_hat = model_predict_fn(X_anom).reshape(-1)
    resid = np.abs(y_anom.reshape(-1) - y_hat)
    det_mask, thr = detect_from_residuals(resid, method=threshold_method, k=k)

    # Alinear máscara verdadera (serie -> targets)
    true_mask_targets = align_mask_to_targets(mask_series, window)

    # Métricas punto a punto
    tp = np.sum(det_mask & true_mask_targets)
    fp = np.sum(det_mask & ~true_mask_targets)
    fn = np.sum(~det_mask & true_mask_targets)
    tn = np.sum(~det_mask & ~true_mask_targets)
    precision = tp / (tp + fp) if (tp+fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp+fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Evento
    ev = event_level_eval(det_mask, true_mask_targets, tol=0)

    # Por tipo + latencia
    # Nota: medimos por tipo sobre la serie base, no alineada a y. Es indicativo.
    hit_rate_by_type = per_type_event_hit_rate(specs, align_mask_to_targets(mask_series, 0))
    latency_by_type = event_latency_by_spec(specs, align_mask_to_targets(det_mask, -window) if window>0 else det_mask)

    return {
        "specs": specs,
        "series_mut": s_mut,
        "mask_series": mask_series,
        "X_anom": X_anom,
        "y_anom": y_anom.reshape(-1),
        "y_hat": y_hat,
        "residuals": resid,
        "det_mask": det_mask,
        "threshold": thr,
        "true_mask_targets": true_mask_targets,
        "point_metrics": {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": precision, "recall": recall, "f1": f1
        },
        "event_metrics": ev,
        "hit_rate_by_type": hit_rate_by_type,
        "latency_by_type": latency_by_type
    }
