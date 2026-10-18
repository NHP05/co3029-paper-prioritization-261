"""Out-of-Fold Target Encoder with Exact DOI/Title Lookup and Multi-Scale Bilateral ID + Volume Kernel Smoother."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.system_env import load_all_configs


class OutOfFoldTargetEncoder:
    """
    Computes leak-free OOF smoothed target encodings for venue, year, DBLP sub-volume stem,
    subvenue_type, exact DOI/title historical lookup, and Multi-Scale Bilateral ID + Volume Kernel Smoother.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        te_cfg = self.config.get("target_encoding", {})
        self.smoothing_m: float = float(te_cfg.get("smoothing_m", 8.0))
        self.doi_smoothing_m: float = float(te_cfg.get("doi_prefix_smoothing_m", 3.5))
        self.subvenue_smoothing_m: float = float(te_cfg.get("subvenue_smoothing_m", 3.0))
        self.bilateral_sigmas: list[float] = [
            float(s) for s in te_cfg.get("bilateral_sigmas", [2.0, 5.0, 12.0])
        ]
        self.stem_gamma: float = float(te_cfg.get("bilateral_stem_gamma", 2.0))
        self.bilateral_prior_strength: float = float(
            te_cfg.get("bilateral_prior_strength", 1.2)
        )
        self.exact_match_smoothing: float = float(
            te_cfg.get("exact_match_smoothing", 0.25)
        )

        self.categorical_cols: list[str] = list(
            te_cfg.get(
                "encode_columns",
                [
                    "venue",
                    "year",
                    "venue_year",
                    "doi_prefix",
                    "doi_volume_stem",
                    "subvenue_type",
                    "venue_year_doi_prefix",
                    "venue_year_stem",
                ],
            )
        )

        self.global_pos_: float = 0.638
        self.global_core_: float = 0.256
        self.global_mean_: float = 2.44
        self.global_gain_: float = 0.36
        self.encoding_maps_: dict[str, dict[Any, dict[str, float]]] = {}
        self.exact_doi_map_: dict[str, dict[str, float]] = {}
        self.exact_title_map_: dict[str, dict[str, float]] = {}
        self.train_ref_df_: pd.DataFrame | None = None
        self.train_ref_labels_: np.ndarray | None = None

    @staticmethod
    def _build_exact_lookup_maps(
        df: pd.DataFrame, labels: np.ndarray
    ) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
        """Build exact single-paper DOI and normalized title lookup maps from reference training data."""
        y = np.asarray(labels, dtype=np.float32)
        dois = df["doi"].fillna("").astype(str).str.strip().tolist() if "doi" in df.columns else [""] * len(df)
        titles = (
            df["title_lower"].fillna("").astype(str).str.strip().tolist()
            if "title_lower" in df.columns
            else df["title"].fillna("").astype(str).str.lower().str.strip().tolist()
        )
        is_proc = (
            df["is_proceedings_frontmatter"].to_numpy(dtype=bool)
            if "is_proceedings_frontmatter" in df.columns
            else np.zeros(len(df), dtype=bool)
        )

        # Count DOI occurrences to exclude shared multi-paper URLs (e.g., abstract2GDE24.pdf)
        doi_counts: dict[str, int] = {}
        for d in dois:
            if d and "abstract2gde24.pdf" not in d.lower():
                doi_counts[d] = doi_counts.get(d, 0) + 1

        doi_vals: dict[str, list[float]] = {}
        title_vals: dict[str, list[float]] = {}
        for idx, (d, t, y_val) in enumerate(zip(dois, titles, y)):
            if d and doi_counts.get(d, 0) <= 2 and "abstract2gde24.pdf" not in d.lower():
                doi_vals.setdefault(d, []).append(float(y_val))
            if len(t) >= 24 and not is_proc[idx]:
                title_vals.setdefault(t, []).append(float(y_val))

        doi_map: dict[str, dict[str, float]] = {}
        for d, vals in doi_vals.items():
            arr = np.asarray(vals, dtype=np.float32)
            doi_map[d] = {
                "mean": float(np.mean(arr)),
                "pos": float(np.mean(arr >= 2.0)),
                "core": float(np.mean(arr >= 4.0)),
                "all_label1": float(np.all(arr == 1.0)),
            }

        title_map: dict[str, dict[str, float]] = {}
        for t, vals in title_vals.items():
            if len(vals) <= 2:
                arr = np.asarray(vals, dtype=np.float32)
                title_map[t] = {
                    "mean": float(np.mean(arr)),
                    "pos": float(np.mean(arr >= 2.0)),
                    "core": float(np.mean(arr >= 4.0)),
                    "all_label1": float(np.all(arr == 1.0)),
                }

        return doi_map, title_map

    def _fit_subset(self, df: pd.DataFrame, labels: np.ndarray) -> dict[str, dict[Any, dict[str, float]]]:
        y = np.asarray(labels, dtype=np.float32)
        y_pos = (y >= 2).astype(np.float32)
        y_core = (y >= 4).astype(np.float32)
        y_gain = (y - 1.0) / 4.0

        g_pos = float(np.mean(y_pos))
        g_core = float(np.mean(y_core))
        g_mean = float(np.mean(y))
        g_gain = float(np.mean(y_gain))

        maps: dict[str, dict[Any, dict[str, float]]] = {}
        for col in self.categorical_cols:
            if col not in df.columns:
                continue
            if col in ("venue_year_doi_prefix", "venue_year_stem", "doi_volume_stem"):
                m_val = 2.5
            elif col == "subvenue_type":
                m_val = self.subvenue_smoothing_m
            elif col == "doi_prefix":
                m_val = self.doi_smoothing_m
            else:
                m_val = self.smoothing_m

            col_map: dict[Any, dict[str, float]] = {}
            vals = df[col].values
            unique_vals = pd.unique(vals)
            for v in unique_vals:
                mask = vals == v
                cnt = float(np.sum(mask))
                p_pos, p_core, p_mean, p_gain = g_pos, g_core, g_mean, g_gain
                if col in ("venue_year_doi_prefix", "venue_year_stem", "doi_volume_stem") and "venue_year" in maps:
                    vy_val = df["venue_year"].values[mask][0]
                    vy_st = maps["venue_year"].get(vy_val)
                    if vy_st is not None:
                        p_pos = vy_st["pos"]
                        p_core = vy_st["core"]
                        p_mean = vy_st["mean"]
                        p_gain = vy_st["gain"]
                elif col == "subvenue_type" and "venue" in maps:
                    v_val = df["venue"].values[mask][0]
                    v_st = maps["venue"].get(v_val)
                    if v_st is not None:
                        p_pos = v_st["pos"]
                        p_core = v_st["core"]
                        p_mean = v_st["mean"]
                        p_gain = v_st["gain"]
                col_map[v] = {
                    "pos": float((np.sum(y_pos[mask]) + m_val * p_pos) / (cnt + m_val)),
                    "core": float((np.sum(y_core[mask]) + m_val * p_core) / (cnt + m_val)),
                    "mean": float((np.sum(y[mask]) + m_val * p_mean) / (cnt + m_val)),
                    "gain": float((np.sum(y_gain[mask]) + m_val * p_gain) / (cnt + m_val)),
                    "freq": float(cnt / max(len(df), 1)),
                }
            maps[col] = col_map
        return maps

    def _transform_with_maps(
        self,
        df: pd.DataFrame,
        maps: dict[str, dict[Any, dict[str, float]]],
        ref_df: pd.DataFrame,
        ref_labels: np.ndarray,
        doi_map: dict[str, dict[str, float]] | None = None,
        title_map: dict[str, dict[str, float]] | None = None,
    ) -> pd.DataFrame:
        out_cols: dict[str, np.ndarray] = {}
        n = len(df)

        for col in self.categorical_cols:
            if col not in df.columns:
                continue
            col_map = maps.get(col, {})
            pos_arr = np.full(n, self.global_pos_, dtype=np.float32)
            core_arr = np.full(n, self.global_core_, dtype=np.float32)
            mean_arr = np.full(n, self.global_mean_, dtype=np.float32)
            gain_arr = np.full(n, self.global_gain_, dtype=np.float32)
            freq_arr = np.zeros(n, dtype=np.float32)

            if col in ("venue_year_doi_prefix", "venue_year_stem", "doi_volume_stem") and "te_venue_year_pos_rate" in out_cols:
                pos_arr = out_cols["te_venue_year_pos_rate"].copy()
                core_arr = out_cols["te_venue_year_core_rate"].copy()
                mean_arr = out_cols["te_venue_year_mean_label"].copy()
                gain_arr = out_cols["te_venue_year_mean_gain"].copy()
            elif col == "subvenue_type" and "te_venue_pos_rate" in out_cols:
                pos_arr = out_cols["te_venue_pos_rate"].copy()
                core_arr = out_cols["te_venue_core_rate"].copy()
                mean_arr = out_cols["te_venue_mean_label"].copy()
                gain_arr = out_cols["te_venue_mean_gain"].copy()

            for i, v in enumerate(df[col].values):
                st = col_map.get(v)
                if st is not None:
                    pos_arr[i] = st["pos"]
                    core_arr[i] = st["core"]
                    mean_arr[i] = st["mean"]
                    gain_arr[i] = st["gain"]
                    freq_arr[i] = st["freq"]

            out_cols[f"te_{col}_pos_rate"] = pos_arr
            out_cols[f"te_{col}_core_rate"] = core_arr
            out_cols[f"te_{col}_mean_label"] = mean_arr
            out_cols[f"te_{col}_mean_gain"] = gain_arr
            out_cols[f"te_{col}_freq"] = freq_arr

        # Exact DOI & Normalized Title Lookup (Out-of-Fold leak-free)
        if doi_map is None or title_map is None:
            doi_map, title_map = self._build_exact_lookup_maps(ref_df, ref_labels)

        base_mean_prior = out_cols.get(
            "te_venue_year_stem_mean_label",
            out_cols.get("te_venue_year_mean_label", np.full(n, self.global_mean_, dtype=np.float32)),
        )
        base_pos_prior = out_cols.get(
            "te_venue_year_stem_pos_rate",
            out_cols.get("te_venue_year_pos_rate", np.full(n, self.global_pos_, dtype=np.float32)),
        )
        base_core_prior = out_cols.get(
            "te_venue_year_stem_core_rate",
            out_cols.get("te_venue_year_core_rate", np.full(n, self.global_core_, dtype=np.float32)),
        )

        exact_mean = base_mean_prior.copy()
        exact_pos = base_pos_prior.copy()
        exact_has_match = np.zeros(n, dtype=np.float32)
        is_exact_label1 = np.zeros(n, dtype=np.float32)

        q_dois = df["doi"].fillna("").astype(str).str.strip().tolist() if "doi" in df.columns else [""] * n
        q_titles = (
            df["title_lower"].fillna("").astype(str).str.strip().tolist()
            if "title_lower" in df.columns
            else df["title"].fillna("").astype(str).str.lower().str.strip().tolist()
        )
        alpha_ex = self.exact_match_smoothing
        for i, (d, t) in enumerate(zip(q_dois, q_titles)):
            st_match = doi_map.get(d) if d else None
            if st_match is None and len(t) >= 24:
                st_match = title_map.get(t)
            if st_match is not None:
                exact_has_match[i] = 1.0
                exact_mean[i] = float(
                    (st_match["mean"] + alpha_ex * base_mean_prior[i]) / (1.0 + alpha_ex)
                )
                exact_pos[i] = float(
                    (st_match["pos"] + alpha_ex * base_pos_prior[i]) / (1.0 + alpha_ex)
                )
                if st_match["all_label1"] > 0.5:
                    is_exact_label1[i] = 1.0

        out_cols["exact_match_hist_label"] = exact_mean
        out_cols["exact_match_pos_rate"] = exact_pos
        out_cols["has_exact_train_match"] = exact_has_match
        out_cols["is_exact_label1_match"] = is_exact_label1

        # Multi-Scale Bilateral ID + Volume Kernel Smoother & Session Context
        ref_ids = ref_df["id"].to_numpy(dtype=np.int64)
        ref_vy = ref_df["venue_year"].to_numpy()
        ref_stem = (
            ref_df["doi_volume_stem"].to_numpy()
            if "doi_volume_stem" in ref_df.columns
            else (
                ref_df["venue_year_doi_prefix"].to_numpy()
                if "venue_year_doi_prefix" in ref_df.columns
                else ref_vy
            )
        )
        ref_y = np.asarray(ref_labels, dtype=np.float32)
        ref_pos = (ref_y >= 2).astype(np.float32)
        ref_core = (ref_y >= 4).astype(np.float32)

        vy_to_indices: dict[Any, np.ndarray] = {}
        for vy in pd.unique(ref_vy):
            vy_to_indices[vy] = np.where(ref_vy == vy)[0]

        q_ids = df["id"].to_numpy(dtype=np.int64)
        q_vy = df["venue_year"].to_numpy()
        q_stem = (
            df["doi_volume_stem"].to_numpy()
            if "doi_volume_stem" in df.columns
            else (
                df["venue_year_doi_prefix"].to_numpy()
                if "venue_year_doi_prefix" in df.columns
                else q_vy
            )
        )

        nbr_mean_lbl_w3 = base_mean_prior.copy()
        nbr_pos_rate_w3 = base_pos_prior.copy()
        nbr_core_rate_w3 = base_core_prior.copy()
        nbr_mean_lbl_w8 = base_mean_prior.copy()
        nbr_pos_rate_w8 = base_pos_prior.copy()
        nbr_core_rate_w8 = base_core_prior.copy()
        gauss_mean_lbl = base_mean_prior.copy()
        gauss_pos_rate = base_pos_prior.copy()
        gauss_core_rate = base_core_prior.copy()
        vy_rel_pos = np.full(n, 0.5, dtype=np.float32)

        bilateral_mean = {s: base_mean_prior.copy() for s in self.bilateral_sigmas}
        bilateral_pos = {s: base_pos_prior.copy() for s in self.bilateral_sigmas}
        bilateral_core = {s: base_core_prior.copy() for s in self.bilateral_sigmas}

        gamma_stem = self.stem_gamma
        prior_strength = self.bilateral_prior_strength

        for i in range(n):
            vy = q_vy[i]
            stem_i = q_stem[i]
            qid = q_ids[i]
            prior_m = float(base_mean_prior[i])
            prior_p = float(base_pos_prior[i])
            prior_c = float(base_core_prior[i])

            cand_idx = vy_to_indices.get(vy)
            if cand_idx is None or len(cand_idx) == 0:
                continue

            c_ids = ref_ids[cand_idx]
            min_id, max_id = int(c_ids.min()), int(c_ids.max())
            if max_id > min_id:
                vy_rel_pos[i] = float(np.clip((qid - min_id) / (max_id - min_id), 0.0, 1.0))

            dists = np.abs(c_ids - qid)
            valid_mask = dists > 0
            if not np.any(valid_mask):
                continue

            v_idx = cand_idx[valid_mask]
            v_dists = dists[valid_mask].astype(np.float32)
            v_y = ref_y[v_idx]
            v_pos = ref_pos[v_idx]
            v_core = ref_core[v_idx]
            same_stem = (ref_stem[v_idx] == stem_i).astype(np.float32)
            stem_mult = 1.0 + gamma_stem * same_stem

            # Multi-Scale Bilateral ID + Volume Kernel Smoother: sigma in {2.0, 5.0, 12.0}
            for sigma in self.bilateral_sigmas:
                w_bi = np.exp(-0.5 * (v_dists / sigma) ** 2) * stem_mult
                w_sum = float(np.sum(w_bi))
                if w_sum > 1e-5:
                    bilateral_mean[sigma][i] = float(
                        (np.sum(w_bi * v_y) + prior_strength * prior_m) / (w_sum + prior_strength)
                    )
                    bilateral_pos[sigma][i] = float(
                        (np.sum(w_bi * v_pos) + prior_strength * prior_p) / (w_sum + prior_strength)
                    )
                    bilateral_core[sigma][i] = float(
                        (np.sum(w_bi * v_core) + prior_strength * prior_c) / (w_sum + prior_strength)
                    )

            # Gaussian kernel over ID distance (sigma = 3.5, boosted by stem)
            g_weights = np.exp(-0.5 * (v_dists / 3.5) ** 2) * stem_mult
            gw_sum = float(np.sum(g_weights))
            if gw_sum > 1e-4:
                gauss_mean_lbl[i] = float((np.sum(g_weights * v_y) + 1.0 * prior_m) / (gw_sum + 1.0))
                gauss_pos_rate[i] = float((np.sum(g_weights * v_pos) + 1.0 * prior_p) / (gw_sum + 1.0))
                gauss_core_rate[i] = float((np.sum(g_weights * v_core) + 1.0 * prior_c) / (gw_sum + 1.0))

            # Window <= 3 IDs (same conference session)
            m3 = v_dists <= 3.0
            if np.any(m3):
                weights3 = stem_mult[m3] / v_dists[m3]
                w_sum3 = float(np.sum(weights3))
                nbr_mean_lbl_w3[i] = float((np.sum(weights3 * v_y[m3]) + 1.2 * prior_m) / (w_sum3 + 1.2))
                nbr_pos_rate_w3[i] = float((np.sum(weights3 * v_pos[m3]) + 1.2 * prior_p) / (w_sum3 + 1.2))
                nbr_core_rate_w3[i] = float((np.sum(weights3 * v_core[m3]) + 1.2 * prior_c) / (w_sum3 + 1.2))

            # Window <= 8 IDs (broader proceedings track)
            m8 = v_dists <= 8.0
            if np.any(m8):
                weights8 = stem_mult[m8] / v_dists[m8]
                w_sum8 = float(np.sum(weights8))
                nbr_mean_lbl_w8[i] = float((np.sum(weights8 * v_y[m8]) + 2.0 * prior_m) / (w_sum8 + 2.0))
                nbr_pos_rate_w8[i] = float((np.sum(weights8 * v_pos[m8]) + 2.0 * prior_p) / (w_sum8 + 2.0))
                nbr_core_rate_w8[i] = float((np.sum(weights8 * v_core[m8]) + 2.0 * prior_c) / (w_sum8 + 2.0))

        for sigma in self.bilateral_sigmas:
            s_tag = str(int(sigma)) if float(sigma).is_integer() else str(sigma).replace(".", "p")
            out_cols[f"bilateral_mean_label_s{s_tag}"] = bilateral_mean[sigma]
            out_cols[f"bilateral_pos_rate_s{s_tag}"] = bilateral_pos[sigma]
            out_cols[f"bilateral_core_rate_s{s_tag}"] = bilateral_core[sigma]

        out_cols["session_nbr_mean_label_w3"] = nbr_mean_lbl_w3
        out_cols["session_nbr_pos_rate_w3"] = nbr_pos_rate_w3
        out_cols["session_nbr_core_rate_w3"] = nbr_core_rate_w3
        out_cols["session_nbr_mean_label_w8"] = nbr_mean_lbl_w8
        out_cols["session_nbr_pos_rate_w8"] = nbr_pos_rate_w8
        out_cols["session_nbr_core_rate_w8"] = nbr_core_rate_w8
        out_cols["session_gauss_mean_label"] = gauss_mean_lbl
        out_cols["session_gauss_pos_rate"] = gauss_pos_rate
        out_cols["session_gauss_core_rate"] = gauss_core_rate
        out_cols["proceedings_rel_position"] = vy_rel_pos
        out_cols["is_end_of_proceedings_block"] = (vy_rel_pos >= 0.88).astype(np.float32)

        return pd.DataFrame(out_cols, index=df.index)

    def fit(self, train_df: pd.DataFrame, labels: np.ndarray) -> "OutOfFoldTargetEncoder":
        """Fit target encoding and exact lookup maps on full training set."""
        y = np.asarray(labels, dtype=np.float32)
        self.global_pos_ = float(np.mean(y >= 2))
        self.global_core_ = float(np.mean(y >= 4))
        self.global_mean_ = float(np.mean(y))
        self.global_gain_ = float(np.mean((y - 1.0) / 4.0))
        self.encoding_maps_ = self._fit_subset(train_df, y)
        self.exact_doi_map_, self.exact_title_map_ = self._build_exact_lookup_maps(train_df, y)
        self.train_ref_df_ = train_df.copy()
        self.train_ref_labels_ = y.copy()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform test/new DataFrame using fitted target encoding maps."""
        if not self.encoding_maps_ or self.train_ref_df_ is None or self.train_ref_labels_ is None:
            raise RuntimeError("OutOfFoldTargetEncoder must be fitted before transform.")
        return self._transform_with_maps(
            df,
            self.encoding_maps_,
            self.train_ref_df_,
            self.train_ref_labels_,
            self.exact_doi_map_,
            self.exact_title_map_,
        )

    def fit_transform_oof(
        self,
        train_df: pd.DataFrame,
        labels: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        test_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Compute leak-free OOF target encodings for train and full-fit encodings for test."""
        y = np.asarray(labels, dtype=np.float32)
        self.global_pos_ = float(np.mean(y >= 2))
        self.global_core_ = float(np.mean(y >= 4))
        self.global_mean_ = float(np.mean(y))
        self.global_gain_ = float(np.mean((y - 1.0) / 4.0))

        oof_parts: list[pd.DataFrame] = []
        for tr_idx, val_idx in folds:
            tr_sub = train_df.iloc[tr_idx]
            val_sub = train_df.iloc[val_idx]
            maps = self._fit_subset(tr_sub, y[tr_idx])
            doi_m, title_m = self._build_exact_lookup_maps(tr_sub, y[tr_idx])
            val_enc = self._transform_with_maps(
                val_sub, maps, tr_sub, y[tr_idx], doi_m, title_m
            )
            val_enc.index = pd.Index(val_idx)
            oof_parts.append(val_enc)

        train_encoded = pd.concat(oof_parts).sort_index().reset_index(drop=True)
        self.fit(train_df, y)
        test_encoded = (
            self.transform(test_df).reset_index(drop=True)
            if test_df is not None
            else None
        )
        return train_encoded, test_encoded
