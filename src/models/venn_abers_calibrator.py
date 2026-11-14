"""Cross-Venn-Abers & Isotonic Ordinal Calibrator fitted strictly on Target-1781 OOF."""

from __future__ import annotations
from bisect import bisect_left
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.utils.logger import get_logger

logger = get_logger(__name__)


def pava_nonincreasing_1d(values: np.ndarray) -> np.ndarray:
    """Exact L2 Pool Adjacent Violators Algorithm projecting onto 1 >= q_0 >= ... >= q_{K-1} >= 0."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)

    # Maintain blocks [mean, weight] enforcing non-increasing order
    blocks: List[List[float]] = []
    for val in arr:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
            m2, w2 = blocks.pop()
            m1, w1 = blocks.pop()
            w_new = w1 + w2
            blocks.append([(m1 * w1 + m2 * w2) / w_new, w_new])

    out = np.empty(n, dtype=np.float64)
    pos = 0
    for mean_val, weight in blocks:
        cnt = int(round(weight))
        out[pos : pos + cnt] = np.clip(mean_val, 0.0, 1.0)
        pos += cnt
    return out


def enforce_cumulative_monotonicity(cum_probs: np.ndarray) -> np.ndarray:
    """Projects each row of (N, 4) cumulative probabilities onto 1 >= P(y>=2) >= ... >= P(y>=5) >= 0."""
    P = np.asarray(cum_probs, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) cumulative probabilities, got shape {P.shape}")
    out = np.empty_like(P)
    for i in range(P.shape[0]):
        out[i] = pava_nonincreasing_1d(P[i])
    return out


def cumulative_to_outputs(cum_probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts monotone (N, 4) [P(y>=2), P(y>=3), P(y>=4), P(y>=5)] into (r_hat, g_hat, probs_5class)."""
    P = enforce_cumulative_monotonicity(cum_probs)
    r_hat = P[:, 0].copy()
    g_hat = np.mean(P, axis=1)

    N = P.shape[0]
    probs_5class = np.zeros((N, 5), dtype=np.float64)
    probs_5class[:, 0] = np.clip(1.0 - P[:, 0], 0.0, 1.0)
    probs_5class[:, 1] = np.clip(P[:, 0] - P[:, 1], 0.0, 1.0)
    probs_5class[:, 2] = np.clip(P[:, 1] - P[:, 2], 0.0, 1.0)
    probs_5class[:, 3] = np.clip(P[:, 2] - P[:, 3], 0.0, 1.0)
    probs_5class[:, 4] = np.clip(P[:, 3], 0.0, 1.0)

    row_sums = np.sum(probs_5class, axis=1, keepdims=True)
    probs_5class = np.where(
        row_sums > 1e-12,
        probs_5class / np.maximum(row_sums, 1e-12),
        np.array([[1.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    return r_hat, g_hat, probs_5class


def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """2D cross product (a - o) x (b - o); > 0 means strictly convex left turn."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _slope(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = b[0] - a[0]
    return (b[1] - a[1]) / dx if dx > 0.0 else 0.0


def _lower_common_tangent_slope(
    lh: List[Tuple[float, float]],
    rh: List[Tuple[float, float]],
) -> float:
    """Finds exact slope of the lower common tangent between left GCM lh and right GCM rh.

    lh: vertices sorted left-to-right (x strictly increasing, slopes strictly increasing).
    rh: vertices sorted left-to-right (x strictly increasing, slopes strictly increasing),
        with all x in rh strictly greater than all x in lh.
    """
    a = len(lh) - 1
    b = len(rh) - 1

    def best_right_for_left(pt_l: Tuple[float, float]) -> float:
        # Minimum slope from pt_l to rh[j] along convex rh
        lo_r, hi_r = 0, b
        while lo_r < hi_r:
            mid_r = (lo_r + hi_r) // 2
            if _slope(pt_l, rh[mid_r]) <= _slope(pt_l, rh[mid_r + 1]):
                hi_r = mid_r
            else:
                lo_r = mid_r + 1
        return _slope(pt_l, rh[lo_r])

    lo_l, hi_l = 0, a
    while lo_l < hi_l:
        mid_l = (lo_l + hi_l) // 2
        s_mid = best_right_for_left(lh[mid_l])
        if mid_l > 0 and _slope(lh[mid_l - 1], lh[mid_l]) > s_mid:
            hi_l = mid_l - 1
        elif mid_l < a and s_mid > _slope(lh[mid_l], lh[mid_l + 1]):
            lo_l = mid_l + 1
        else:
            return s_mid

    return best_right_for_left(lh[lo_l])


class InductiveVennAbers:
    """Exact fast Inductive Venn-Abers Predictor (IVAP) via GCM lower common tangents."""

    def __init__(self) -> None:
        self._u: np.ndarray = np.empty(0, dtype=np.float64)
        self._P: List[Tuple[float, float]] = []
        self._lh_states: List[List[Tuple[float, float]]] = []
        self._rh_states: List[List[Tuple[float, float]]] = []
        self._L: int = 0
        self._fallback_prior: float = 0.5
        self._is_fitted: bool = False

    def fit(self, scores: np.ndarray, targets: np.ndarray) -> "InductiveVennAbers":
        """Precomputes prefix & suffix Greatest Convex Minorants in O(L)."""
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if len(s) == 0:
            self._u = np.empty(0, dtype=np.float64)
            self._L = 0
            self._fallback_prior = 0.5
            self._is_fitted = True
            return self

        self._fallback_prior = float(np.mean(y))
        order = np.argsort(s, kind="mergesort")
        s_sorted = s[order]
        y_sorted = y[order]

        # Collapse identical calibration scores into (unique_s, weight, pos_sum)
        u_vals: List[float] = []
        pts: List[Tuple[float, float]] = [(0.0, 0.0)]
        cum_w = 0.0
        cum_y = 0.0
        i = 0
        n = len(s_sorted)
        while i < n:
            val = float(s_sorted[i])
            j = i + 1
            while j < n and s_sorted[j] == val:
                j += 1
            w_blk = float(j - i)
            y_blk = float(np.sum(y_sorted[i:j]))
            u_vals.append(val)
            cum_w += w_blk
            cum_y += y_blk
            pts.append((cum_w, cum_y))
            i = j

        self._u = np.asarray(u_vals, dtype=np.float64)
        self._P = pts
        L = len(u_vals)
        self._L = L

        # Forward pass: left lower convex hull GCM(P_0..P_k) for each k in 0..L
        lh_states: List[List[Tuple[float, float]]] = [None] * (L + 1)  # type: ignore
        lh: List[Tuple[float, float]] = []
        for k in range(L + 1):
            pt = pts[k]
            while len(lh) >= 2 and _cross(lh[-2], lh[-1], pt) <= 0.0:
                lh.pop()
            lh.append(pt)
            lh_states[k] = list(lh)

        # Backward pass: right lower convex hull GCM(P_k..P_L) stored left-to-right for each k in 0..L
        rh_states: List[List[Tuple[float, float]]] = [None] * (L + 1)  # type: ignore
        rh_rev: List[Tuple[float, float]] = []
        for k in range(L, -1, -1):
            pt = pts[k]
            while len(rh_rev) >= 2 and _cross(pt, rh_rev[-1], rh_rev[-2]) <= 0.0:
                rh_rev.pop()
            rh_rev.append(pt)
            rh_states[k] = rh_rev[::-1]

        self._lh_states = lh_states
        self._rh_states = rh_states
        self._is_fitted = True
        return self

    def _eval_single(self, score: float) -> Tuple[float, float]:
        if self._L == 0:
            return 0.0, 1.0

        u = self._u
        L = self._L
        idx = bisect_left(u, score)
        if idx < L and u[idx] == score:
            # Ties: merge into block idx (left P_0..P_idx, right P_{idx+1}..P_L + (1, dy))
            k_left = idx
            k_right = idx + 1
        else:
            # Strict gap u[idx-1] < score < u[idx]
            k_left = idx
            k_right = idx

        lh = self._lh_states[k_left]
        rh_base = self._rh_states[k_right]

        rh0 = [(x + 1.0, y) for (x, y) in rh_base]
        rh1 = [(x + 1.0, y + 1.0) for (x, y) in rh_base]

        p0 = float(np.clip(_lower_common_tangent_slope(lh, rh0), 0.0, 1.0))
        p1 = float(np.clip(_lower_common_tangent_slope(lh, rh1), 0.0, 1.0))
        return p0, p1

    def predict_bounds(self, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns Venn-Abers lower and upper probability bounds (p0, p1)."""
        if not self._is_fitted:
            raise ValueError("InductiveVennAbers must be fitted before prediction.")
        s = np.asarray(scores, dtype=np.float64)
        n = len(s)
        p0 = np.empty(n, dtype=np.float64)
        p1 = np.empty(n, dtype=np.float64)
        cache: Dict[float, Tuple[float, float]] = {}
        for i, val in enumerate(s):
            v = float(val)
            if v not in cache:
                cache[v] = self._eval_single(v)
            p0[i], p1[i] = cache[v]
        return p0, p1

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        """Returns regularized minimax Venn-Abers probability p = p1 / (1 - p0 + p1)."""
        p0, p1 = self.predict_bounds(scores)
        denom = 1.0 - p0 + p1
        return np.where(denom > 1e-12, p1 / np.maximum(denom, 1e-12), self._fallback_prior)


def _prob_to_logit(scores: np.ndarray) -> np.ndarray:
    """Safely converts probability-scale scores (0, 1) to stabilized log-odds."""
    arr = np.asarray(scores, dtype=np.float64)
    pc = np.clip(arr, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))[:, None]


class VennAbersCalibrator:
    """Binary Inductive/Cross Venn-Abers Calibrator (zero hardcoded venue rules)."""

    _SUPPORTED_METHODS = ("venn_abers", "isotonic", "platt", "hybrid_venn_abers")

    def __init__(self, method: str = "venn_abers", smooth_alpha: float = 0.85) -> None:
        if method not in self._SUPPORTED_METHODS:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.0, 1.0))
        self._ivap: Optional[InductiveVennAbers] = None
        self._iso: Optional[IsotonicRegression] = None
        self._platt: Optional[LogisticRegression] = None
        self._prior: float = 0.5

    def fit(self, scores: np.ndarray, targets: np.ndarray) -> "VennAbersCalibrator":
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        self._prior = float(np.mean(y)) if len(y) > 0 else 0.5
        if self.method in ("venn_abers", "hybrid_venn_abers"):
            self._ivap = InductiveVennAbers().fit(s, y)
        if self.method in ("platt", "hybrid_venn_abers"):
            y_int = (y >= 0.5).astype(np.int64)
            if len(np.unique(y_int)) >= 2:
                self._platt = LogisticRegression(C=2.0, solver="lbfgs", max_iter=300)
                self._platt.fit(_prob_to_logit(s), y_int)
            else:
                self._platt = None
        if self.method == "isotonic":
            self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)
        return self

    def predict_bounds(self, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.method in ("venn_abers", "hybrid_venn_abers"):
            if self._ivap is None:
                raise ValueError("VennAbersCalibrator is not fitted.")
            return self._ivap.predict_bounds(scores)
        p = self.predict_proba(scores)
        return p, p

    def predict_platt_proba(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if self._platt is None:
            return np.full(len(s), self._prior, dtype=np.float64)
        return np.clip(self._platt.predict_proba(_prob_to_logit(s))[:, 1], 1e-6, 1.0 - 1e-6)

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if self.method == "venn_abers":
            if self._ivap is None:
                raise ValueError("VennAbersCalibrator is not fitted.")
            return self._ivap.predict_proba(s)
        if self.method == "platt":
            return self.predict_platt_proba(s)
        if self.method == "hybrid_venn_abers":
            if self._ivap is None:
                raise ValueError("VennAbersCalibrator is not fitted.")
            p_va = self._ivap.predict_proba(s)
            p_pl = self.predict_platt_proba(s)
            return np.clip((1.0 - self.smooth_alpha) * p_va + self.smooth_alpha * p_pl, 1e-6, 1.0 - 1e-6)
        if self._iso is None:
            raise ValueError("VennAbersCalibrator is not fitted.")
        return np.clip(self._iso.predict(s), 0.0, 1.0)


class CrossVennAbersOrdinalCalibrator:
    """Nested Leave-One-Fold-Out Cross-Venn-Abers / Hybrid / Platt / Isotonic Ordinal Calibrator.

    Strictly fits ONLY on Target-1781 (is_target_domain == True and ~is_frontmatter)
    out-of-fold predictions, never allowing Hist-713 rows into calibration fitting.
    Enforces cumulative monotonicity 1 >= P(y>=2) >= P(y>=3) >= P(y>=4) >= P(y>=5) >= 0
    via per-row PAVA projection.
    """

    THRESHOLDS = (2, 3, 4, 5)
    _SUPPORTED_METHODS = ("venn_abers", "isotonic", "platt", "hybrid_venn_abers")

    def __init__(self, method: str = "venn_abers", smooth_alpha: float = 0.85) -> None:
        if method not in self._SUPPORTED_METHODS:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.smooth_alpha = float(np.clip(smooth_alpha, 0.0, 1.0))
        self.fold_calibrators: Dict[int, Dict[int, VennAbersCalibrator]] = {}
        self.folds_seen: List[int] = []
        self.is_fitted: bool = False

    def fit_transform_oof(
        self,
        raw_cum_oof: np.ndarray,
        y: np.ndarray,
        folds: np.ndarray,
        is_target_domain: np.ndarray,
        is_frontmatter: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Fits nested LOFO calibrators strictly on Target-1781 rows and returns calibrated OOF outputs."""
        S = np.asarray(raw_cum_oof, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        f_arr = np.asarray(folds, dtype=np.int64)
        target_mask = np.asarray(is_target_domain, dtype=bool)
        fm_mask = np.zeros(len(y_arr), dtype=bool) if is_frontmatter is None else np.asarray(is_frontmatter, dtype=bool)

        if S.ndim != 2 or S.shape[1] != 4:
            raise ValueError(f"Expected raw_cum_oof shape (N, 4), got {S.shape}")
        if not np.any(target_mask & (~fm_mask)):
            raise ValueError("Calibration requires at least one non-frontmatter Target-domain sample.")

        N = len(y_arr)
        cal_raw = np.zeros((N, 4), dtype=np.float64)
        p0_oof = np.zeros((N, 4), dtype=np.float64)
        p1_oof = np.zeros((N, 4), dtype=np.float64)

        self.fold_calibrators.clear()
        unique_folds = sorted(int(k) for k in np.unique(f_arr[target_mask]) if int(k) >= 0)
        if not unique_folds:
            unique_folds = sorted(int(k) for k in np.unique(f_arr) if int(k) >= 0)
        self.folds_seen = unique_folds

        for k in unique_folds:
            # Strict Target-1781 LOFO calibration fit pool: NEVER include Hist-713!
            cal_idx = np.flatnonzero((f_arr != k) & target_mask & (~fm_mask))
            if len(cal_idx) == 0:
                cal_idx = np.flatnonzero(target_mask & (~fm_mask))
            assert np.all(target_mask[cal_idx]), "Hist-713 leaked into Target-1781 calibration set!"

            val_idx = np.flatnonzero(f_arr == k)
            fold_cals: Dict[int, VennAbersCalibrator] = {}

            for c_idx, c in enumerate(self.THRESHOLDS):
                z_cal = (y_arr[cal_idx] >= float(c)).astype(np.float64)
                cal = VennAbersCalibrator(method=self.method, smooth_alpha=self.smooth_alpha).fit(
                    S[cal_idx, c_idx], z_cal
                )
                fold_cals[c] = cal

                if len(val_idx) > 0:
                    p0_k, p1_k = cal.predict_bounds(S[val_idx, c_idx])
                    p0_oof[val_idx, c_idx] = p0_k
                    p1_oof[val_idx, c_idx] = p1_k
                    cal_raw[val_idx, c_idx] = cal.predict_proba(S[val_idx, c_idx])

            self.fold_calibrators[k] = fold_cals

        cum_mono = enforce_cumulative_monotonicity(cal_raw)
        cum_mono[fm_mask] = 0.0
        r_hat, g_hat, probs_5class = cumulative_to_outputs(cum_mono)
        r_hat[fm_mask] = 0.0
        g_hat[fm_mask] = 0.0
        probs_5class[fm_mask] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

        self.is_fitted = True
        logger.info(
            f"Fitted CrossVennAbersOrdinalCalibrator ({self.method}) across {len(unique_folds)} folds "
            f"strictly on {int(np.sum(target_mask & (~fm_mask)))} Target-domain rows."
        )
        return {
            "cum_probs": cum_mono,
            "r_hat": r_hat,
            "g_hat": g_hat,
            "probs_5class": probs_5class,
            "p0": p0_oof,
            "p1": p1_oof,
        }

    def predict(
        self,
        raw_cum_test: np.ndarray | Sequence[np.ndarray],
        is_frontmatter: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Applies Cross-Venn-Abers calibration to test predictions (per-fold or averaged)."""
        if not self.is_fitted or not self.folds_seen:
            raise ValueError("CrossVennAbersOrdinalCalibrator must be fitted before predict().")

        arr = np.asarray(raw_cum_test, dtype=np.float64)
        n_folds = len(self.folds_seen)

        if arr.ndim == 3:
            if arr.shape[0] != n_folds or arr.shape[2] != 4:
                raise ValueError(f"Expected ({n_folds}, N, 4), got {arr.shape}")
            per_fold = arr
        elif arr.ndim == 2 and arr.shape[1] == 4:
            per_fold = np.broadcast_to(arr[None, :, :], (n_folds, arr.shape[0], 4))
        else:
            raise ValueError(f"Unsupported raw_cum_test shape: {arr.shape}")

        N = per_fold.shape[1]
        fm_mask = np.zeros(N, dtype=bool) if is_frontmatter is None else np.asarray(is_frontmatter, dtype=bool)

        eps = 1e-12
        cal_raw = np.zeros((N, 4), dtype=np.float64)

        for c_idx, c in enumerate(self.THRESHOLDS):
            if self.method in ("venn_abers", "hybrid_venn_abers"):
                log_p1 = np.zeros(N, dtype=np.float64)
                log_one_minus_p0 = np.zeros(N, dtype=np.float64)
                pl_acc = np.zeros(N, dtype=np.float64)
                for f_pos, k in enumerate(self.folds_seen):
                    p0_k, p1_k = self.fold_calibrators[k][c].predict_bounds(per_fold[f_pos, :, c_idx])
                    log_p1 += np.log(np.clip(p1_k, eps, 1.0))
                    log_one_minus_p0 += np.log(np.clip(1.0 - p0_k, eps, 1.0))
                    if self.method == "hybrid_venn_abers":
                        pl_acc += self.fold_calibrators[k][c].predict_platt_proba(per_fold[f_pos, :, c_idx])
                gm_p1 = np.exp(log_p1 / float(n_folds))
                gm_1mp0 = np.exp(log_one_minus_p0 / float(n_folds))
                p_va = gm_p1 / np.maximum(gm_1mp0 + gm_p1, eps)
                if self.method == "hybrid_venn_abers":
                    p_pl = pl_acc / float(n_folds)
                    cal_raw[:, c_idx] = np.clip(
                        (1.0 - self.smooth_alpha) * p_va + self.smooth_alpha * p_pl, 1e-6, 1.0 - 1e-6
                    )
                else:
                    cal_raw[:, c_idx] = p_va
            elif self.method == "platt":
                acc = np.zeros(N, dtype=np.float64)
                for f_pos, k in enumerate(self.folds_seen):
                    acc += self.fold_calibrators[k][c].predict_platt_proba(per_fold[f_pos, :, c_idx])
                cal_raw[:, c_idx] = acc / float(n_folds)
            else:
                acc = np.zeros(N, dtype=np.float64)
                for f_pos, k in enumerate(self.folds_seen):
                    acc += self.fold_calibrators[k][c].predict_proba(per_fold[f_pos, :, c_idx])
                cal_raw[:, c_idx] = acc / float(n_folds)

        cum_mono = enforce_cumulative_monotonicity(cal_raw)
        cum_mono[fm_mask] = 0.0
        r_hat, g_hat, probs_5class = cumulative_to_outputs(cum_mono)
        r_hat[fm_mask] = 0.0
        g_hat[fm_mask] = 0.0
        probs_5class[fm_mask] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

        return {
            "cum_probs": cum_mono,
            "r_hat": r_hat,
            "g_hat": g_hat,
            "probs_5class": probs_5class,
        }
