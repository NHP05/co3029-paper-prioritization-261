"""Unconstrained Dinkelbach Fractional Solver and MC-298 Minimum Bayes Risk (MBR) Optimizer."""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def scale_aligned_weights(m: int, N: int) -> np.ndarray:
    """Computes exact hypergeometric scale-aligned position weights w_r^{(298)}.

    Formula:
        w_r^{(298)} = 1 / log2(2 + (r - 1) * 297 / (N - 1))   for r = 1, ..., m.

    Boundary identities:
        - r = 1  -> w_1 = 1 / log2(2) = 1.0
        - N = 298 -> w_r = 1 / log2(r + 1)
    """
    if m <= 0:
        return np.empty(0, dtype=np.float64)
    if N <= 1:
        return np.ones(m, dtype=np.float64)
    ranks_zero = np.arange(m, dtype=np.float64)
    return 1.0 / np.log2(2.0 + ranks_zero * (297.0 / float(N - 1)))


def _sort_order_descending(
    g_hat: np.ndarray,
    cand_indices: np.ndarray,
    ids: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    """Orders candidate indices strictly descending by g_hat with deterministic ascending str(id) tie-break."""
    if ids is None:
        id_strs = [str(int(i)) for i in range(len(g_hat))]
    else:
        id_strs = [str(x) for x in ids]

    ordered = sorted(
        (int(i) for i in cand_indices),
        key=lambda idx: (-float(g_hat[idx]), id_strs[idx]),
    )
    return np.asarray(ordered, dtype=np.int64)


def compute_expected_wcrc_components(
    active_mask: np.ndarray,
    r_hat: np.ndarray,
    g_hat: np.ndarray,
    N_total: Optional[int] = None,
    ids: Optional[Sequence[Any]] = None,
    is_frontmatter: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes expected scale-aligned Q(S), R(S), and harmonic score H(S) for an active mask."""
    mask = np.asarray(active_mask, dtype=bool).copy()
    r = np.asarray(r_hat, dtype=np.float64).copy()
    g = np.asarray(g_hat, dtype=np.float64).copy()
    if is_frontmatter is not None:
        fm = np.asarray(is_frontmatter, dtype=bool)
        mask[fm] = False
        r[fm] = 0.0
        g[fm] = 0.0
    n_pool = len(r) if N_total is None else int(N_total)

    sel = np.flatnonzero(mask)
    m = len(sel)
    n_plus = float(np.sum(r))
    if m == 0 or n_plus <= 1e-12:
        return {"Q": 0.0, "R": 0.0, "Score": 0.0, "active_count": float(m)}

    ordered = _sort_order_descending(g, sel, ids=ids)
    w = scale_aligned_weights(m, n_pool)
    q_val = float(np.dot(w, g[ordered]) / np.sum(w))
    r_val = float(np.sum(r[ordered]) / n_plus)
    denom = q_val + r_val
    score = float((2.0 * q_val * r_val) / denom) if denom > 1e-15 else 0.0
    return {"Q": q_val, "R": r_val, "Score": score, "active_count": float(m)}


class DinkelbachWCRCSolver:
    """Unconstrained Dinkelbach Fractional Coordinate Ascent Solver for expected WCRC-298.

    Maintains internal ranking strictly descending by g_hat and maximizes the Dinkelbach
    harmonic fractional surrogate:
        Phi_lambda(S) = 2 * Q(S) * R(S) - lambda * (Q(S) + R(S)),
    with lambda <- 2 * Q(S) * R(S) / (Q(S) + R(S)) across outer iterations, checking all
    symmetric 1-add, 1-remove, and 1-swap moves until a stationary fixed point is reached.
    """

    def __init__(
        self,
        max_outer_iters: int = 25,
        max_inner_iters: int = 120,
        tol: float = 1e-12,
        swap_chunk_size: int = 128,
    ) -> None:
        self.max_outer_iters = int(max_outer_iters)
        self.max_inner_iters = int(max_inner_iters)
        self.tol = float(tol)
        self.swap_chunk_size = int(swap_chunk_size)

    def _eval_state(
        self,
        active: np.ndarray,
        g_c: np.ndarray,
        r_c: np.ndarray,
        w: np.ndarray,
        W_cum: np.ndarray,
        n_plus: float,
    ) -> Tuple[float, float, float, float, float]:
        sel_pos = np.flatnonzero(active)
        m = len(sel_pos)
        if m == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        num_q = float(np.dot(w[:m], g_c[sel_pos]))
        q_val = num_q / float(W_cum[m])
        sum_r = float(np.sum(r_c[sel_pos]))
        r_val = sum_r / n_plus
        denom = q_val + r_val
        h_val = (2.0 * q_val * r_val) / denom if denom > 1e-15 else 0.0
        return q_val, r_val, h_val, num_q, sum_r

    def _best_one_add(
        self,
        sel_pos: np.ndarray,
        out_pos: np.ndarray,
        g_c: np.ndarray,
        r_c: np.ndarray,
        w: np.ndarray,
        W_cum: np.ndarray,
        num_q: float,
        sum_r: float,
        n_plus: float,
        lam: float,
    ) -> Tuple[float, int]:
        m = len(sel_pos)
        if len(out_pos) == 0:
            return -np.inf, -1

        ins_k = np.searchsorted(sel_pos, out_pos)
        suff_right = np.zeros(m + 1, dtype=np.float64)
        if m > 0:
            dw_right = (w[1 : m + 1] - w[:m]) * g_c[sel_pos]
            suff_right[:m] = np.cumsum(dw_right[::-1])[::-1]

        num_q_new = num_q + w[ins_k] * g_c[out_pos] + suff_right[ins_k]
        q_new = num_q_new / float(W_cum[m + 1])
        r_new = (sum_r + r_c[out_pos]) / n_plus
        phi_new = 2.0 * q_new * r_new - lam * (q_new + r_new)
        best_idx = int(np.argmax(phi_new))
        return float(phi_new[best_idx]), int(out_pos[best_idx])

    def _best_one_remove(
        self,
        sel_pos: np.ndarray,
        g_c: np.ndarray,
        r_c: np.ndarray,
        w: np.ndarray,
        W_cum: np.ndarray,
        num_q: float,
        sum_r: float,
        n_plus: float,
        lam: float,
    ) -> Tuple[float, int]:
        m = len(sel_pos)
        if m <= 1:
            return -np.inf, -1

        suff_left = np.zeros(m, dtype=np.float64)
        dw_left = (w[: m - 1] - w[1:m]) * g_c[sel_pos[1:]]
        suff_left[: m - 1] = np.cumsum(dw_left[::-1])[::-1]

        num_q_new = num_q - w[:m] * g_c[sel_pos] + suff_left
        q_new = num_q_new / float(W_cum[m - 1])
        r_new = (sum_r - r_c[sel_pos]) / n_plus
        phi_new = 2.0 * q_new * r_new - lam * (q_new + r_new)
        best_idx = int(np.argmax(phi_new))
        return float(phi_new[best_idx]), int(sel_pos[best_idx])

    def _best_one_swap(
        self,
        sel_pos: np.ndarray,
        out_pos: np.ndarray,
        g_c: np.ndarray,
        r_c: np.ndarray,
        w: np.ndarray,
        W_cum: np.ndarray,
        num_q: float,
        sum_r: float,
        n_plus: float,
        lam: float,
    ) -> Tuple[float, int, int]:
        m = len(sel_pos)
        n_out = len(out_pos)
        if m == 0 or n_out == 0:
            return -np.inf, -1, -1

        den_q = float(W_cum[m])
        ins_k = np.searchsorted(sel_pos, out_pos)

        # Prefix sums for exact O(1) swap evaluation:
        # P_left[a] = sum_{t=1}^{a-1} (w[t-1] - w[t]) * g[sel_pos[t]]
        p_left = np.zeros(m + 1, dtype=np.float64)
        if m > 1:
            p_left[2 : m + 1] = np.cumsum((w[: m - 1] - w[1:m]) * g_c[sel_pos[1:]])

        # P_right[a] = sum_{t=0}^{a-1} (w[t+1] - w[t]) * g[sel_pos[t]]
        p_right = np.zeros(m + 1, dtype=np.float64)
        if m > 1:
            p_right[1:m] = np.cumsum((w[1:m] - w[: m - 1]) * g_c[sel_pos[: m - 1]])
            p_right[m] = p_right[m - 1]

        k_arr = np.arange(m, dtype=np.int64)
        g_sel = g_c[sel_pos]
        r_sel = r_c[sel_pos]
        w_sel = w[:m]

        # Precompute j-only terms for both cases (k < kp and kp <= k)
        j_left_term = -(w_sel * g_sel + p_left[k_arr + 1])  # used when k < kp
        j_right_term = p_right[k_arr] - w_sel * g_sel       # used when kp <= k

        best_phi = -np.inf
        best_i = -1
        best_j = -1

        chunk = max(1, self.swap_chunk_size)
        for start in range(0, n_out, chunk):
            end = min(n_out, start + chunk)
            o_idx = out_pos[start:end]
            kp = ins_k[start:end]

            g_o = g_c[o_idx]
            r_o = r_c[o_idx]

            # Out-only terms:
            # When kp > 0 and k < kp: i lands at rank kp - 1
            kp_m1 = np.maximum(0, kp - 1)
            i_left_term = w[kp_m1] * g_o + p_left[kp]
            # When kp <= k: i lands at rank kp
            kp_clip = np.minimum(kp, m - 1)
            i_right_term = w[kp_clip] * g_o - p_right[kp]

            mask_k_lt_kp = k_arr[None, :] < kp[:, None]
            delta_num = np.where(
                mask_k_lt_kp,
                i_left_term[:, None] + j_left_term[None, :],
                i_right_term[:, None] + j_right_term[None, :],
            )

            q_new = (num_q + delta_num) / den_q
            r_new = (sum_r + (r_o[:, None] - r_sel[None, :])) / n_plus
            phi_mat = 2.0 * q_new * r_new - lam * (q_new + r_new)

            flat_idx = int(np.argmax(phi_mat))
            local_phi = float(phi_mat.ravel()[flat_idx])
            if local_phi > best_phi:
                best_phi = local_phi
                ci, cj = divmod(flat_idx, m)
                best_i = int(o_idx[ci])
                best_j = int(sel_pos[cj])

        return best_phi, best_i, best_j

    def solve(
        self,
        r_hat: np.ndarray,
        g_hat: np.ndarray,
        is_frontmatter: Optional[np.ndarray] = None,
        ids: Optional[Sequence[Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Finds unconstrained optimal active set S* via Dinkelbach Coordinate Ascent.

        Frontmatter items (is_frontmatter == True) are excluded deterministically BEFORE solving.
        """
        r = np.clip(np.asarray(r_hat, dtype=np.float64), 0.0, 1.0).copy()
        g = np.clip(np.asarray(g_hat, dtype=np.float64), 0.0, 1.0).copy()
        N = len(r)
        if N == 0:
            return np.zeros(0, dtype=bool), {"active_count": 0, "m_star": 0, "expected_Score": 0.0}

        fm_mask = np.zeros(N, dtype=bool)
        if is_frontmatter is not None:
            fm_mask = np.asarray(is_frontmatter, dtype=bool)
            r[fm_mask] = 0.0
            g[fm_mask] = 0.0

        cand_raw = np.flatnonzero(~fm_mask)
        M = len(cand_raw)
        n_plus = float(np.sum(r[cand_raw]))
        if M == 0 or n_plus <= 1e-12:
            return np.zeros(N, dtype=bool), {
                "total_papers": N,
                "active_count": 0,
                "m_star": 0,
                "expected_Q": 0.0,
                "expected_R": 0.0,
                "expected_Score": 0.0,
                "dinkelbach_lambda": 0.0,
                "n_outer_iters": 0,
                "n_moves": 0,
                "zero_rate": 1.0,
            }

        cand_order = _sort_order_descending(g, cand_raw, ids=ids)
        g_c = g[cand_order]
        r_c = r[cand_order]

        w = scale_aligned_weights(M, N)
        W_cum = np.concatenate([[0.0], np.cumsum(w)])

        # Unconstrained prefix initialization over ALL m in {1, ..., M}
        cum_wg = np.cumsum(w * g_c)
        cum_r = np.cumsum(r_c)
        q_pref = cum_wg / W_cum[1:]
        r_pref = cum_r / n_plus
        denom_pref = q_pref + r_pref
        h_pref = np.where(denom_pref > 1e-15, (2.0 * q_pref * r_pref) / np.maximum(denom_pref, 1e-15), 0.0)
        best_prefix_m = int(np.argmax(h_pref)) + 1

        active = np.zeros(M, dtype=bool)
        active[:best_prefix_m] = True

        q_curr, r_curr, lam, num_q, sum_r = self._eval_state(active, g_c, r_c, w, W_cum, n_plus)
        total_moves = 0
        n_add = 0
        n_remove = 0
        n_swap = 0
        outer_iters = 0

        for outer in range(self.max_outer_iters):
            outer_iters = outer + 1
            moved_in_outer = False

            for _ in range(self.max_inner_iters):
                sel_pos = np.flatnonzero(active)
                out_pos = np.flatnonzero(~active)
                phi_curr = 2.0 * q_curr * r_curr - lam * (q_curr + r_curr)

                phi_add, add_i = self._best_one_add(
                    sel_pos, out_pos, g_c, r_c, w, W_cum, num_q, sum_r, n_plus, lam
                )
                phi_rem, rem_j = self._best_one_remove(
                    sel_pos, g_c, r_c, w, W_cum, num_q, sum_r, n_plus, lam
                )
                phi_swp, swp_i, swp_j = self._best_one_swap(
                    sel_pos, out_pos, g_c, r_c, w, W_cum, num_q, sum_r, n_plus, lam
                )

                best_phi = max(phi_add, phi_rem, phi_swp)
                if best_phi <= phi_curr + self.tol:
                    break

                if phi_add >= phi_rem and phi_add >= phi_swp and add_i >= 0:
                    active[add_i] = True
                    n_add += 1
                elif phi_rem >= phi_swp and rem_j >= 0:
                    active[rem_j] = False
                    n_remove += 1
                elif swp_i >= 0 and swp_j >= 0:
                    active[swp_i] = True
                    active[swp_j] = False
                    n_swap += 1
                else:
                    break

                total_moves += 1
                moved_in_outer = True
                q_curr, r_curr, _, num_q, sum_r = self._eval_state(active, g_c, r_c, w, W_cum, n_plus)

            denom = q_curr + r_curr
            new_lam = (2.0 * q_curr * r_curr) / denom if denom > 1e-15 else 0.0
            if not moved_in_outer or abs(new_lam - lam) <= self.tol:
                lam = new_lam
                break
            lam = new_lam

        active_mask = np.zeros(N, dtype=bool)
        selected_orig = cand_order[active]
        active_mask[selected_orig] = True
        active_mask[fm_mask] = False

        m_star = int(np.sum(active_mask))
        diagnostics = {
            "total_papers": N,
            "candidate_papers": M,
            "active_count": m_star,
            "m_star": m_star,
            "init_prefix_m": best_prefix_m,
            "expected_Q": float(q_curr),
            "expected_R": float(r_curr),
            "expected_Score": float(lam),
            "dinkelbach_lambda": float(lam),
            "n_outer_iters": outer_iters,
            "n_moves": total_moves,
            "n_add": n_add,
            "n_remove": n_remove,
            "n_swap": n_swap,
            "zero_rate": float(1.0 - m_star / N),
            "selected_order_idx": selected_orig,
        }
        logger.info(
            f"DinkelbachWCRCSolver converged: m*={m_star}/{N} (init_prefix={best_prefix_m}, "
            f"moves={total_moves} [+{n_add}/-{n_remove}/~{n_swap}]), "
            f"E[Q]={q_curr:.5f}, E[R]={r_curr:.5f}, E[Score]={lam:.5f}"
        )
        return active_mask, diagnostics


class MC298MBRSolver:
    """Monte Carlo 298-Paper Minimum Bayes Risk (MBR) Optimizer.

    Initialized from unconstrained Dinkelbach S_0, optimizes expected actual WCRC-298
    across B fixed-seed stratified 298-paper posterior scenarios:
        y^{(b)} ~ prod_i Categorical(p_hat_i)
    using exact 1-add, 1-remove, and boundary/local 1-swap coordinate ascent.
    Frontmatter items (is_frontmatter == True) are deterministically excluded BEFORE solving.
    """

    def __init__(
        self,
        n_scenarios: int = 500,
        sample_size: int = 298,
        seed: int = 42,
        max_iters: int = 120,
        swap_cand_k: int = 64,
        tol: float = 1e-10,
    ) -> None:
        self.n_scenarios = int(n_scenarios)
        self.sample_size = int(sample_size)
        self.seed = int(seed)
        self.max_iters = int(max_iters)
        self.swap_cand_k = int(swap_cand_k)
        self.tol = float(tol)

    @staticmethod
    def _stratified_sample_indices(
        rng: np.random.Generator,
        N: int,
        sample_size: int,
        venues: Optional[Sequence[Any]] = None,
    ) -> np.ndarray:
        """Draws a stratified subsample without replacement of size min(sample_size, N)."""
        if N <= sample_size:
            return np.arange(N, dtype=np.int64)
        if venues is None:
            return np.sort(rng.choice(N, size=sample_size, replace=False))

        v_arr = np.asarray([str(v).strip().lower() for v in venues])
        unique_v, counts_v = np.unique(v_arr, return_counts=True)
        raw_alloc = counts_v.astype(np.float64) * (float(sample_size) / float(N))
        alloc = np.floor(raw_alloc).astype(np.int64)
        alloc = np.minimum(alloc, counts_v)

        remainder = int(sample_size - np.sum(alloc))
        if remainder > 0:
            frac = raw_alloc - alloc
            order = np.argsort(-frac)
            for idx in order:
                if remainder == 0:
                    break
                if alloc[idx] < counts_v[idx]:
                    alloc[idx] += 1
                    remainder -= 1

        chosen: List[np.ndarray] = []
        for v_name, k_take in zip(unique_v, alloc):
            if k_take <= 0:
                continue
            pool = np.flatnonzero(v_arr == v_name)
            chosen.append(rng.choice(pool, size=int(k_take), replace=False))
        return np.sort(np.concatenate(chosen))

    def _build_scenarios(
        self,
        probs_5class: np.ndarray,
        fm_mask: np.ndarray,
        cand_order: np.ndarray,
        venues: Optional[Sequence[Any]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generates B fixed-seed stratified 298-paper scenarios aligned to cand_order (length M).

        Returns:
            in_scen: bool array (B, M), True iff candidate index is drawn in scenario b.
            gain_scen: float64 array (B, M), gain (y-1)/4 when in_scen else 0.
            pos_scen: float64 array (B, M), 1.0 if (in_scen and y >= 2) else 0.
            n_pos_scen: float64 array (B,), total worthwhile papers in scenario b (including any split items).
        """
        rng = np.random.default_rng(self.seed)
        N = len(probs_5class)
        M = len(cand_order)
        B = self.n_scenarios
        k_draw = min(self.sample_size, N)

        # Map original index -> position in cand_order (-1 for frontmatter)
        orig_to_cand = np.full(N, -1, dtype=np.int64)
        orig_to_cand[cand_order] = np.arange(M, dtype=np.int64)

        p_norm = np.clip(np.asarray(probs_5class, dtype=np.float64), 0.0, 1.0)
        row_sums = np.sum(p_norm, axis=1, keepdims=True)
        p_norm = np.where(row_sums > 0, p_norm / np.maximum(row_sums, 1e-12), np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
        p_norm[fm_mask] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        cdf = np.cumsum(p_norm, axis=1)
        cdf[:, -1] = 1.0

        in_scen = np.zeros((B, M), dtype=bool)
        gain_scen = np.zeros((B, M), dtype=np.float64)
        pos_scen = np.zeros((B, M), dtype=np.float64)
        n_pos_scen = np.zeros(B, dtype=np.float64)

        for b in range(B):
            sub_orig = self._stratified_sample_indices(rng, N, k_draw, venues=venues)
            u = rng.random(len(sub_orig))
            # Sample labels in {1, 2, 3, 4, 5}
            y_sub = np.sum(u[:, None] > cdf[sub_orig], axis=1) + 1
            y_sub[fm_mask[sub_orig]] = 1

            n_pos_scen[b] = float(np.sum(y_sub >= 2))
            c_pos = orig_to_cand[sub_orig]
            valid = c_pos >= 0
            c_valid = c_pos[valid]
            y_valid = y_sub[valid]

            in_scen[b, c_valid] = True
            gain_scen[b, c_valid] = (y_valid - 1.0) / 4.0
            pos_scen[b, c_valid] = (y_valid >= 2).astype(np.float64)

        return in_scen, gain_scen, pos_scen, n_pos_scen

    @staticmethod
    def _eval_scenarios_vectorized(
        active: np.ndarray,
        in_scen: np.ndarray,
        gain_scen: np.ndarray,
        pos_scen: np.ndarray,
        n_pos_scen: np.ndarray,
        w298: np.ndarray,
        W298_cum: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Computes exact per-scenario (H_b, num_q_b, sum_r_b, m_b) for active mask."""
        B = in_scen.shape[0]
        act_in = in_scen & active[None, :]  # (B, M)
        ranks_0 = np.cumsum(act_in, axis=1) - 1  # (B, M)
        m_b = np.sum(act_in, axis=1)  # (B,)

        w_assigned = np.where(act_in, w298[np.maximum(ranks_0, 0)], 0.0)
        num_q_b = np.sum(w_assigned * gain_scen, axis=1)
        sum_r_b = np.sum(np.where(act_in, pos_scen, 0.0), axis=1)

        den_q_b = W298_cum[m_b]
        valid = (m_b > 0) & (n_pos_scen > 0) & (den_q_b > 0)
        q_b = np.where(valid, num_q_b / np.maximum(den_q_b, 1e-12), 0.0)
        r_b = np.where(valid, sum_r_b / np.maximum(n_pos_scen, 1.0), 0.0)
        denom = q_b + r_b
        h_b = np.where(valid & (denom > 1e-15), (2.0 * q_b * r_b) / np.maximum(denom, 1e-15), 0.0)
        return h_b, num_q_b, sum_r_b, m_b

    def _eval_one_add_all(
        self,
        active: np.ndarray,
        out_pos: np.ndarray,
        in_scen: np.ndarray,
        gain_scen: np.ndarray,
        pos_scen: np.ndarray,
        n_pos_scen: np.ndarray,
        w298: np.ndarray,
        W298_cum: np.ndarray,
        h_base: np.ndarray,
        num_q_b: np.ndarray,
        sum_r_b: np.ndarray,
        m_b: np.ndarray,
    ) -> np.ndarray:
        """Returns expected delta E[H_b(S + i) - H_b(S)] for every i in out_pos."""
        if len(out_pos) == 0:
            return np.empty(0, dtype=np.float64)

        B, M = in_scen.shape
        act_in = in_scen & active[None, :]  # (B, M)
        # Insertion rank before column j in each scenario: number of active items in scen strictly before j
        ins_all = np.cumsum(act_in, axis=1) - act_in.astype(np.int64)  # (B, M)

        # Shift delta for active items at col >= j: weight shifts w[r] -> w[r+1]
        ranks_0 = np.cumsum(act_in, axis=1) - 1
        r_safe = np.clip(ranks_0, 0, M - 1)
        dw_right = np.where(act_in, (w298[r_safe + 1] - w298[r_safe]) * gain_scen, 0.0)
        # Suffix sum over strictly greater positions (or >= j, since out_pos is not in act_in)
        suff_right = np.cumsum(dw_right[:, ::-1], axis=1)[:, ::-1]  # (B, M)

        u_o = in_scen[:, out_pos]  # (B, n_out)
        k_o = ins_all[:, out_pos]  # (B, n_out)
        num_new = num_q_b[:, None] + w298[k_o] * gain_scen[:, out_pos] + suff_right[:, out_pos]
        den_new = W298_cum[m_b[:, None] + 1]
        sum_r_new = sum_r_b[:, None] + pos_scen[:, out_pos]

        valid = u_o & (n_pos_scen[:, None] > 0) & (den_new > 0)
        q_new = num_new / np.maximum(den_new, 1e-12)
        r_new = sum_r_new / np.maximum(n_pos_scen[:, None], 1.0)
        denom = q_new + r_new
        h_new = np.where(valid & (denom > 1e-15), (2.0 * q_new * r_new) / np.maximum(denom, 1e-15), np.where(u_o, 0.0, h_base[:, None]))
        delta_h = np.where(u_o, h_new - h_base[:, None], 0.0)
        return np.mean(delta_h, axis=0)

    def _eval_one_remove_all(
        self,
        active: np.ndarray,
        sel_pos: np.ndarray,
        in_scen: np.ndarray,
        gain_scen: np.ndarray,
        pos_scen: np.ndarray,
        n_pos_scen: np.ndarray,
        w298: np.ndarray,
        W298_cum: np.ndarray,
        h_base: np.ndarray,
        num_q_b: np.ndarray,
        sum_r_b: np.ndarray,
        m_b: np.ndarray,
    ) -> np.ndarray:
        """Returns expected delta E[H_b(S - j) - H_b(S)] for every j in sel_pos."""
        m = len(sel_pos)
        if m <= 1:
            return np.full(m, -np.inf, dtype=np.float64)

        act_in = in_scen & active[None, :]
        ranks_0 = np.cumsum(act_in, axis=1) - 1  # (B, M)
        r_pos = np.maximum(0, ranks_0)

        # Left shift for active items with rank >= 1: w[r] -> w[r-1]
        dw_left = np.where(act_in & (ranks_0 >= 1), (w298[np.maximum(0, ranks_0 - 1)] - w298[r_pos]) * gain_scen, 0.0)
        # Exclusive suffix sum (strictly right of column c)
        total_dw = np.sum(dw_left, axis=1, keepdims=True)
        incl_pref = np.cumsum(dw_left, axis=1)
        suff_left_excl = total_dw - incl_pref  # (B, M)

        u_s = in_scen[:, sel_pos]  # (B, m)
        r_s = r_pos[:, sel_pos]
        num_new = num_q_b[:, None] - w298[r_s] * gain_scen[:, sel_pos] + suff_left_excl[:, sel_pos]
        m_new = np.maximum(0, m_b[:, None] - 1)
        den_new = W298_cum[m_new]
        sum_r_new = sum_r_b[:, None] - pos_scen[:, sel_pos]

        valid = u_s & (m_new > 0) & (n_pos_scen[:, None] > 0) & (den_new > 0)
        q_new = np.where(valid, num_new / np.maximum(den_new, 1e-12), 0.0)
        r_new = np.where(valid, sum_r_new / np.maximum(n_pos_scen[:, None], 1.0), 0.0)
        denom = q_new + r_new
        h_new = np.where(valid & (denom > 1e-15), (2.0 * q_new * r_new) / np.maximum(denom, 1e-15), 0.0)
        delta_h = np.where(u_s, h_new - h_base[:, None], 0.0)
        return np.mean(delta_h, axis=0)

    def _eval_one_swap_candidates(
        self,
        active: np.ndarray,
        out_cands: np.ndarray,
        sel_cands: np.ndarray,
        in_scen: np.ndarray,
        gain_scen: np.ndarray,
        pos_scen: np.ndarray,
        n_pos_scen: np.ndarray,
        w298: np.ndarray,
        W298_cum: np.ndarray,
        h_base: np.ndarray,
        num_q_b: np.ndarray,
        sum_r_b: np.ndarray,
        m_b: np.ndarray,
    ) -> Tuple[float, int, int]:
        """Evaluates exact MBR objective delta across candidate pairs (out_cands x sel_cands)."""
        n_out = len(out_cands)
        n_sel = len(sel_cands)
        if n_out == 0 or n_sel == 0:
            return -np.inf, -1, -1

        B, M = in_scen.shape
        act_in = in_scen & active[None, :]
        ranks_0 = np.cumsum(act_in, axis=1) - 1  # (B, M)
        r_safe = np.clip(ranks_0, 0, M - 1)
        ins_all = np.cumsum(act_in, axis=1) - act_in.astype(np.int64)  # (B, M)

        # Scenario-wise prefix sums along column index M for fast swap delta lookup:
        # pref_left_col[b, c] = sum_{t < c, t in act_in[b]} (w[r_t - 1] - w[r_t]) * g_t   (for r_t >= 1)
        dw_left_col = np.where(
            act_in & (ranks_0 >= 1),
            (w298[np.maximum(0, ranks_0 - 1)] - w298[r_safe]) * gain_scen,
            0.0,
        )
        pref_left_col = np.zeros((B, M + 1), dtype=np.float64)
        pref_left_col[:, 1:] = np.cumsum(dw_left_col, axis=1)

        # pref_right_col[b, c] = sum_{t < c, t in act_in[b]} (w[r_t + 1] - w[r_t]) * g_t
        dw_right_col = np.where(
            act_in,
            (w298[r_safe + 1] - w298[r_safe]) * gain_scen,
            0.0,
        )
        pref_right_col = np.zeros((B, M + 1), dtype=np.float64)
        pref_right_col[:, 1:] = np.cumsum(dw_right_col, axis=1)

        # Precompute scenario-wise single add and single remove H_b for one-sided scenarios
        # 1) When i in U_b, j not in U_b -> pure add(i)
        suff_right_col = pref_right_col[:, -1:] - pref_right_col[:, :-1]
        k_o = ins_all[:, out_cands]  # (B, n_out)
        u_o = in_scen[:, out_cands]
        g_o = gain_scen[:, out_cands]
        pos_o = pos_scen[:, out_cands]

        num_add = num_q_b[:, None] + w298[k_o] * g_o + suff_right_col[:, out_cands]
        den_add = W298_cum[m_b[:, None] + 1]
        q_add = num_add / np.maximum(den_add, 1e-12)
        r_add = (sum_r_b[:, None] + pos_o) / np.maximum(n_pos_scen[:, None], 1.0)
        d_add = q_add + r_add
        h_add = np.where(
            u_o & (n_pos_scen[:, None] > 0) & (den_add > 0) & (d_add > 1e-15),
            (2.0 * q_add * r_add) / np.maximum(d_add, 1e-15),
            0.0,
        )
        delta_add_only = np.where(u_o, h_add - h_base[:, None], 0.0)  # (B, n_out)

        # 2) When j in U_b, i not in U_b -> pure remove(j)
        suff_left_excl = pref_left_col[:, -1:] - pref_left_col[:, 1:]
        r_s = np.maximum(0, ranks_0[:, sel_cands])
        u_s = in_scen[:, sel_cands]
        g_s = gain_scen[:, sel_cands]
        pos_s = pos_scen[:, sel_cands]

        num_rem = num_q_b[:, None] - w298[r_s] * g_s + suff_left_excl[:, sel_cands]
        m_rem = np.maximum(0, m_b[:, None] - 1)
        den_rem = W298_cum[m_rem]
        q_rem = np.where(m_rem > 0, num_rem / np.maximum(den_rem, 1e-12), 0.0)
        r_rem = (sum_r_b[:, None] - pos_s) / np.maximum(n_pos_scen[:, None], 1.0)
        d_rem = q_rem + r_rem
        h_rem = np.where(
            u_s & (m_rem > 0) & (n_pos_scen[:, None] > 0) & (den_rem > 0) & (d_rem > 1e-15),
            (2.0 * q_rem * r_rem) / np.maximum(d_rem, 1e-15),
            0.0,
        )
        delta_rem_only = np.where(u_s, h_rem - h_base[:, None], 0.0)  # (B, n_sel)

        # 3) Both i, j in U_b -> exact swap in U_b (m_b unchanged -> den = W298_cum[m_b])
        den_swp = W298_cum[m_b]  # (B,)
        j_lt_i_const = sel_cands[None, :] < out_cands[:, None]  # (n_out, n_sel)

        pl_o = pref_left_col[:, out_cands]          # (B, n_out)
        pl_s_next = pref_left_col[:, sel_cands + 1] # (B, n_sel)
        pr_o = pref_right_col[:, out_cands]         # (B, n_out)
        pr_s = pref_right_col[:, sel_cands]         # (B, n_sel)

        i_left = w298[np.maximum(0, k_o - 1)] * g_o + pl_o
        j_left = -(w298[r_s] * g_s + pl_s_next)
        i_right = w298[k_o] * g_o - pr_o
        j_right = pr_s - w298[r_s] * g_s

        best_delta = -np.inf
        best_i = -1
        best_j = -1

        chunk_i = 16
        for s_i in range(0, n_out, chunk_i):
            e_i = min(n_out, s_i + chunk_i)
            both_u = u_o[:, s_i:e_i, None] & u_s[:, None, :]  # (B, c_i, n_sel)
            only_o = u_o[:, s_i:e_i, None] & (~u_s[:, None, :])
            only_s = (~u_o[:, s_i:e_i, None]) & u_s[:, None, :]

            d_num_both = np.where(
                j_lt_i_const[None, s_i:e_i, :],
                i_left[:, s_i:e_i, None] + j_left[:, None, :],
                i_right[:, s_i:e_i, None] + j_right[:, None, :],
            )
            q_both = (num_q_b[:, None, None] + d_num_both) / np.maximum(den_swp[:, None, None], 1e-12)
            r_both = (sum_r_b[:, None, None] + pos_o[:, s_i:e_i, None] - pos_s[:, None, :]) / np.maximum(
                n_pos_scen[:, None, None], 1.0
            )
            denom_both = q_both + r_both
            h_both = np.where(
                both_u & (m_b[:, None, None] > 0) & (n_pos_scen[:, None, None] > 0) & (denom_both > 1e-15),
                (2.0 * q_both * r_both) / np.maximum(denom_both, 1e-15),
                0.0,
            )
            delta_both = np.where(both_u, h_both - h_base[:, None, None], 0.0)

            total_delta_mat = (
                delta_both
                + np.where(only_o, delta_add_only[:, s_i:e_i, None], 0.0)
                + np.where(only_s, delta_rem_only[:, None, :], 0.0)
            )
            mean_delta = np.mean(total_delta_mat, axis=0)  # (c_i, n_sel)
            flat = int(np.argmax(mean_delta))
            val = float(mean_delta.ravel()[flat])
            if val > best_delta:
                best_delta = val
                ci, cj = divmod(flat, n_sel)
                best_i = int(out_cands[s_i + ci])
                best_j = int(sel_cands[cj])

        return best_delta, best_i, best_j

    def solve(
        self,
        probs_5class: np.ndarray,
        g_hat: np.ndarray,
        venues: Optional[Sequence[Any]] = None,
        is_frontmatter: Optional[np.ndarray] = None,
        ids: Optional[Sequence[Any]] = None,
        init_active_mask: Optional[np.ndarray] = None,
        r_hat: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Optimizes expected actual WCRC-298 across B posterior scenarios starting from Dinkelbach S_0."""
        p5 = np.asarray(probs_5class, dtype=np.float64)
        g = np.clip(np.asarray(g_hat, dtype=np.float64), 0.0, 1.0).copy()
        N = len(p5)
        if N == 0:
            return np.zeros(0, dtype=bool), {"final_active_count": 0, "final_mc_score": 0.0}

        fm_mask = np.zeros(N, dtype=bool)
        if is_frontmatter is not None:
            fm_mask = np.asarray(is_frontmatter, dtype=bool)
            g[fm_mask] = 0.0

        r_eff = (1.0 - p5[:, 0]) if r_hat is None else np.clip(np.asarray(r_hat, dtype=np.float64), 0.0, 1.0).copy()
        r_eff[fm_mask] = 0.0

        cand_raw = np.flatnonzero(~fm_mask)
        M = len(cand_raw)
        if M == 0:
            return np.zeros(N, dtype=bool), {
                "init_active_count": 0,
                "final_active_count": 0,
                "init_mc_score": 0.0,
                "final_mc_score": 0.0,
                "mc_gain": 0.0,
                "n_moves": 0,
                "n_add": 0,
                "n_remove": 0,
                "n_swap": 0,
                "expected_score_std": 0.0,
            }

        cand_order = _sort_order_descending(g, cand_raw, ids=ids)

        if init_active_mask is None:
            s0_mask, _ = DinkelbachWCRCSolver().solve(
                r_hat=r_eff,
                g_hat=g,
                is_frontmatter=fm_mask,
                ids=ids,
            )
        else:
            s0_mask = np.asarray(init_active_mask, dtype=bool).copy()
            s0_mask[fm_mask] = False

        active = s0_mask[cand_order].copy()
        if not np.any(active):
            active[0] = True

        in_scen, gain_scen, pos_scen, n_pos_scen = self._build_scenarios(
            probs_5class=p5,
            fm_mask=fm_mask,
            cand_order=cand_order,
            venues=venues,
        )

        # Exact WCRC-298 position weights inside each 298-paper (or min(N, 298)) scenario
        k_draw = min(self.sample_size, N)
        w298 = 1.0 / np.log2(np.arange(1, M + 2, dtype=np.float64) + 1.0)
        W298_cum = np.concatenate([[0.0], np.cumsum(w298)])

        h_b, num_q_b, sum_r_b, m_b = self._eval_scenarios_vectorized(
            active, in_scen, gain_scen, pos_scen, n_pos_scen, w298, W298_cum
        )
        init_score = float(np.mean(h_b))
        init_count = int(np.sum(active))

        n_moves = 0
        n_add = 0
        n_remove = 0
        n_swap = 0

        for _ in range(self.max_iters):
            sel_pos = np.flatnonzero(active)
            out_pos = np.flatnonzero(~active)

            add_deltas = self._eval_one_add_all(
                active, out_pos, in_scen, gain_scen, pos_scen, n_pos_scen,
                w298, W298_cum, h_b, num_q_b, sum_r_b, m_b
            )
            rem_deltas = self._eval_one_remove_all(
                active, sel_pos, in_scen, gain_scen, pos_scen, n_pos_scen,
                w298, W298_cum, h_b, num_q_b, sum_r_b, m_b
            )

            best_add_delta = float(np.max(add_deltas)) if len(add_deltas) > 0 else -np.inf
            best_add_i = int(out_pos[int(np.argmax(add_deltas))]) if len(add_deltas) > 0 else -1

            best_rem_delta = float(np.max(rem_deltas)) if len(rem_deltas) > 0 else -np.inf
            best_rem_j = int(sel_pos[int(np.argmax(rem_deltas))]) if len(rem_deltas) > 0 else -1

            # Evaluate 1-swap across top candidate out/in items (exhaustive when small)
            if len(out_pos) * len(sel_pos) <= self.swap_cand_k * self.swap_cand_k:
                out_cands = out_pos
                sel_cands = sel_pos
            else:
                top_o = np.argsort(-add_deltas)[: min(self.swap_cand_k, len(out_pos))]
                top_s = np.argsort(-rem_deltas)[: min(self.swap_cand_k, len(sel_pos))]
                out_cands = np.sort(out_pos[top_o])
                sel_cands = np.sort(sel_pos[top_s])

            best_swp_delta, swp_i, swp_j = self._eval_one_swap_candidates(
                active, out_cands, sel_cands, in_scen, gain_scen, pos_scen, n_pos_scen,
                w298, W298_cum, h_b, num_q_b, sum_r_b, m_b
            )

            best_move = max(best_add_delta, best_rem_delta, best_swp_delta)
            if best_move <= self.tol:
                break

            if best_add_delta >= best_rem_delta and best_add_delta >= best_swp_delta and best_add_i >= 0:
                active[best_add_i] = True
                n_add += 1
            elif best_rem_delta >= best_swp_delta and best_rem_j >= 0:
                active[best_rem_j] = False
                n_remove += 1
            elif swp_i >= 0 and swp_j >= 0:
                active[swp_i] = True
                active[swp_j] = False
                n_swap += 1
            else:
                break

            n_moves += 1
            h_b, num_q_b, sum_r_b, m_b = self._eval_scenarios_vectorized(
                active, in_scen, gain_scen, pos_scen, n_pos_scen, w298, W298_cum
            )

        final_score = float(np.mean(h_b))
        final_std = float(np.std(h_b))
        active_mask = np.zeros(N, dtype=bool)
        selected_orig = cand_order[active]
        active_mask[selected_orig] = True
        active_mask[fm_mask] = False

        diagnostics = {
            "total_papers": N,
            "scenario_count": self.n_scenarios,
            "scenario_size": k_draw,
            "init_active_count": init_count,
            "final_active_count": int(np.sum(active_mask)),
            "init_mc_score": init_score,
            "final_mc_score": final_score,
            "mc_gain": float(final_score - init_score),
            "expected_score_std": final_std,
            "n_moves": n_moves,
            "n_add": n_add,
            "n_remove": n_remove,
            "n_swap": n_swap,
            "zero_rate": float(1.0 - np.mean(active_mask)),
            "selected_order_idx": selected_orig,
        }
        logger.info(
            f"MC298MBRSolver (B={self.n_scenarios}, k={k_draw}): "
            f"m*={init_count}->{diagnostics['final_active_count']}/{N}, "
            f"E[WCRC-298]: {init_score:.5f} -> {final_score:.5f} (+{diagnostics['mc_gain']:.5f}, "
            f"moves={n_moves} [+{n_add}/-{n_remove}/~{n_swap}])"
        )
        return active_mask, diagnostics
