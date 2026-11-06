"""DBLP Alphabetical Reset & Contiguous Sub-Volume Block Miner (Method-4 Breakthrough 1).

Discovers contiguous proceedings/workshop sub-blocks within each (venue, year) by tracking:
1. DOI prefix regime transitions (Publisher DOI vs CEUR-WS vs SemanticScholar Workshop papers),
2. Alphabetical wrap-around boundaries of first_author_last_name (A -> Z resets between Main Track and Workshops),
3. Frontmatter and hardware-crypto sub-volume boundaries.

Extracts strictly Out-of-Fold (Zero-Leakage) sub-block Empirical Bayes expectations,
same-first-author same-(venue, year) twin signals, and strictly in-block bilateral ID kernel gains.
"""

from __future__ import annotations
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


class DBLPSubblockMiner:
    """Mines DBLP contiguous sub-volume blocks and alphabetical reset boundaries strictly Out-of-Fold."""

    def __init__(self, bayes_c: float = 3.0) -> None:
        self.bayes_c = bayes_c
        self.paper_block_meta: Dict[int, Dict[str, Any]] = {}
        self.subblock_papers_all: Dict[str, List[int]] = {}

        # Fold-supervised statistics (strictly from train_df)
        self.global_mean_gain: float = 0.28
        self.global_read_rate: float = 0.62
        self.global_core_rate: float = 0.22
        self.venue_priors: Dict[str, Dict[str, float]] = {}
        self.subblock_train_records: Dict[str, List[Dict[str, float]]] = {}
        self.fa_vy_train_records: Dict[Tuple[str, int, str], List[Dict[str, float]]] = {}
        self.is_transductive_built: bool = False
        self.is_fitted: bool = False

    @staticmethod
    def extract_first_author_norm_and_lastname(authors_str: Any) -> Tuple[str, str]:
        """Extracts normalized first author full name and alphabetical surname token."""
        if not isinstance(authors_str, str) or not authors_str.strip():
            return "", ""
        first_raw = authors_str.split(",")[0].strip()
        fa_norm = Preprocessor.norm_author(first_raw)
        if not fa_norm:
            return "", ""
        tokens = [t for t in fa_norm.replace("-", " ").split() if any(c.isalpha() for c in t)]
        if not tokens:
            return fa_norm, ""
        surname = "".join(c for c in tokens[-1].lower() if c.isalpha())
        return fa_norm, surname

    @staticmethod
    def classify_doi_regime(doi_str: Any) -> str:
        """Classifies DOI into publisher main track, CEUR workshop, or SemanticScholar/unindexed."""
        s = str(doi_str).lower().strip()
        if any(p in s for p in ("10.1007", "10.24963", "10.4230", "10.1109", "10.1145", "10.1613", "10.29007")):
            return "publisher"
        if "ceur-ws" in s:
            return "ceur"
        return "s2_workshop"

    @staticmethod
    def _label_to_gain(y: float) -> float:
        """Maps ordinal label y in {1..5} to normalized exponential utility (2^{y-1} - 1) / 15."""
        return float((2.0 ** (y - 1.0) - 1.0) / 15.0)

    def build_transductive_subblocks(self, all_papers_df: pd.DataFrame) -> pd.DataFrame:
        """Segments the combined 3,090-paper dataset sorted by id ascending into contiguous DBLP subblocks."""
        df_sorted = all_papers_df.sort_values("id", ascending=True).reset_index(drop=True).copy()
        N = len(df_sorted)

        pids = df_sorted["id"].values.astype(int)
        venues = df_sorted["venue"].astype(str).str.lower().values
        years = pd.to_numeric(df_sorted.get("year", 2020), errors="coerce").fillna(2020).values.astype(int)
        authors_col = df_sorted.get("authors", pd.Series([""] * N)).fillna("").values
        dois_col = df_sorted.get("doi", pd.Series([""] * N)).fillna("").values
        fm_col = pd.to_numeric(df_sorted.get("is_frontmatter_collision", 0), errors="coerce").fillna(0).values.astype(int)
        krypto_col = pd.to_numeric(df_sorted.get("is_kr_unverified_hardware_crypto", 0), errors="coerce").fillna(0).values.astype(int)

        fa_norms: List[str] = []
        fa_surnames: List[str] = []
        doi_regimes: List[str] = []
        for idx in range(N):
            fn, ln = self.extract_first_author_norm_and_lastname(authors_col[idx])
            fa_norms.append(fn)
            fa_surnames.append(ln)
            doi_regimes.append(self.classify_doi_regime(dois_col[idx]))

        subblock_ids: List[str] = []
        boundaries = np.zeros(N, dtype=int)

        block_counter = 0
        recent_surnames: List[str] = []
        block_has_publisher = False
        block_len = 0

        for i in range(N):
            is_new_block = False
            if i == 0:
                is_new_block = True
            else:
                # 1. Venue or Year boundary
                if venues[i] != venues[i - 1] or years[i] != years[i - 1]:
                    is_new_block = True
                # 2. Frontmatter isolation boundary
                elif fm_col[i] == 1 or fm_col[i - 1] == 1:
                    is_new_block = True
                # 3. Hardware crypto workshop isolation (e.g., KR 2018 Krypto-Tag 1154..1182)
                elif krypto_col[i] != krypto_col[i - 1]:
                    is_new_block = True
                # 4. CEUR-WS workshop volume boundary
                elif (doi_regimes[i] == "ceur") != (doi_regimes[i - 1] == "ceur"):
                    is_new_block = True
                else:
                    curr_ln = fa_surnames[i]
                    # Check Transition from pure S2 workshop block into Publisher Main Track
                    if not block_has_publisher and block_len >= 4 and doi_regimes[i] == "publisher":
                        # Verify if current or next paper starts near beginning of alphabet or publisher sequence
                        next_reg = doi_regimes[i + 1] if (i + 1 < N and venues[i + 1] == venues[i] and years[i + 1] == years[i]) else "publisher"
                        if next_reg == "publisher" or (curr_ln and curr_ln[0] <= "c"):
                            is_new_block = True

                    # Check Alphabetical Wrap-Around (Z -> A reset)
                    if not is_new_block and curr_ln and len(recent_surnames) >= 3:
                        # Compute 75th percentile initial char of recent surnames in current block
                        recent_ords = [ord(s[0]) for s in recent_surnames[-6:] if s]
                        if recent_ords:
                            ref_ord = float(np.percentile(recent_ords, 75))
                            curr_ord = ord(curr_ln[0])
                            # Look ahead 1 step to confirm it's a genuine block reset and not a single noisy entry
                            next_ln = ""
                            for k_next in range(i + 1, min(N, i + 4)):
                                if venues[k_next] == venues[i] and years[k_next] == years[i] and fa_surnames[k_next]:
                                    next_ln = fa_surnames[k_next]
                                    break
                            next_ord = ord(next_ln[0]) if next_ln else curr_ord

                            # Wrap from second half of alphabet (>= 'o') back to early alphabet (<= 'd')
                            if ref_ord >= ord("o") and curr_ord <= ord("d") and next_ord <= ord("f"):
                                is_new_block = True

            if is_new_block:
                block_counter += 1
                boundaries[i] = 1
                recent_surnames = []
                block_has_publisher = False
                block_len = 0

            if fm_col[i] == 1:
                b_id = f"{venues[i]}_{years[i]}_fm_{pids[i]}"
            else:
                b_id = f"{venues[i]}_{years[i]}_blk_{block_counter}"

            subblock_ids.append(b_id)
            block_len += 1
            if doi_regimes[i] == "publisher":
                block_has_publisher = True
            if fa_surnames[i]:
                recent_surnames.append(fa_surnames[i])

        self.paper_block_meta.clear()
        self.subblock_papers_all.clear()

        for i in range(N):
            pid = int(pids[i])
            b_id = subblock_ids[i]
            if b_id not in self.subblock_papers_all:
                self.subblock_papers_all[b_id] = []
            self.subblock_papers_all[b_id].append(pid)

        for i in range(N):
            pid = int(pids[i])
            b_id = subblock_ids[i]
            blk_list = self.subblock_papers_all[b_id]
            pos_idx = blk_list.index(pid)
            rel_pos = float(pos_idx) / max(1.0, float(len(blk_list) - 1))
            self.paper_block_meta[pid] = {
                "id": pid,
                "venue": venues[i],
                "year": int(years[i]),
                "fa_norm": fa_norms[i],
                "fa_surname": fa_surnames[i],
                "doi_regime": doi_regimes[i],
                "subblock_id": b_id,
                "block_boundary": int(boundaries[i]),
                "subblock_size": len(blk_list),
                "inblock_rel_pos": rel_pos,
            }

        df_sorted["dblp_subblock_id"] = subblock_ids
        df_sorted["block_boundary"] = boundaries
        df_sorted["first_author_last_name"] = fa_surnames
        self.is_transductive_built = True
        logger.info(
            f"Built DBLP Contiguous Sub-Volume Blocks across {N} papers: "
            f"discovered {len(self.subblock_papers_all)} contiguous sub-blocks."
        )
        return df_sorted

    def fit(self, train_df: pd.DataFrame) -> "DBLPSubblockMiner":
        """Fits Out-of-Fold subblock and same-first-author statistics strictly on train_df."""
        if not self.is_transductive_built:
            self.build_transductive_subblocks(train_df)

        self.subblock_train_records.clear()
        self.fa_vy_train_records.clear()
        self.venue_priors.clear()

        # Filter out frontmatter collisions to avoid poisoning subblock / twin-author statistics
        is_fm = (train_df.get("is_frontmatter_collision", 0) == 1) | (train_df.get("paper_role", "") == "FRONTMATTER")
        clean_df = train_df[~is_fm] if (~is_fm).any() else train_df

        y_all = clean_df["Label"].values.astype(float)
        gains_all = np.array([self._label_to_gain(y) for y in y_all], dtype=np.float64)
        reads_all = (y_all >= 2.0).astype(np.float64)
        cores_all = (y_all >= 4.0).astype(np.float64)

        self.global_mean_gain = float(np.mean(gains_all)) if len(gains_all) > 0 else 0.28
        self.global_read_rate = float(np.mean(reads_all)) if len(reads_all) > 0 else 0.62
        self.global_core_rate = float(np.mean(cores_all)) if len(cores_all) > 0 else 0.22

        # Compute venue-specific Empirical Bayes priors
        venues_col = clean_df["venue"].astype(str).str.lower().values
        for v in np.unique(venues_col):
            m_v = (venues_col == v)
            self.venue_priors[v] = {
                "mean_gain": float(np.mean(gains_all[m_v])),
                "read_rate": float(np.mean(reads_all[m_v])),
                "core_rate": float(np.mean(cores_all[m_v])),
            }

        for _, row in train_df.iterrows():
            # Skip frontmatter collisions and proceedings to avoid poisoning subblock / twin-author statistics
            if row.get("is_frontmatter_collision", 0) == 1 or str(row.get("paper_role", "")) == "FRONTMATTER":
                continue

            pid = int(row["id"])
            y = float(row["Label"])
            gain = self._label_to_gain(y)
            is_read = float(y >= 2.0)
            is_core = float(y >= 4.0)
            is_skip = float(y == 1.0)

            meta = self.paper_block_meta.get(pid)
            if meta is None:
                v_str = str(row.get("venue", "")).lower()
                yr_val = int(row.get("year", 2020))
                fn, ln = self.extract_first_author_norm_and_lastname(row.get("authors", ""))
                b_id = f"{v_str}_{yr_val}_fallback"
            else:
                v_str = meta["venue"]
                yr_val = meta["year"]
                fn = meta["fa_norm"]
                b_id = meta["subblock_id"]

            rec = {
                "id": pid,
                "label": y,
                "gain": gain,
                "read": is_read,
                "core": is_core,
                "skip": is_skip,
            }

            if b_id not in self.subblock_train_records:
                self.subblock_train_records[b_id] = []
            self.subblock_train_records[b_id].append(rec)

            if fn:
                key_fa = (v_str, yr_val, fn)
                if key_fa not in self.fa_vy_train_records:
                    self.fa_vy_train_records[key_fa] = []
                self.fa_vy_train_records[key_fa].append(rec)

        self.is_fitted = True
        return self

    def extract_features(self, query_df: pd.DataFrame) -> np.ndarray:
        """Extracts 12 strictly Out-of-Fold DBLP subblock, twin-author, and in-block kernel features."""
        N = len(query_df)
        feats = np.zeros((N, 12), dtype=np.float32)

        for idx, (_, row) in enumerate(query_df.iterrows()):
            pid = int(row["id"])
            meta = self.paper_block_meta.get(pid)
            if meta is not None:
                v_str = meta["venue"]
                yr_val = meta["year"]
                fn = meta["fa_norm"]
                b_id = meta["subblock_id"]
                rel_pos = meta["inblock_rel_pos"]
            else:
                v_str = str(row.get("venue", "")).lower()
                yr_val = int(row.get("year", 2020))
                fn, _ = self.extract_first_author_norm_and_lastname(row.get("authors", ""))
                b_id = f"{v_str}_{yr_val}_fallback"
                rel_pos = 0.5

            v_prior = self.venue_priors.get(v_str, {
                "mean_gain": self.global_mean_gain,
                "read_rate": self.global_read_rate,
                "core_rate": self.global_core_rate,
            })
            prior_gain = v_prior["mean_gain"]
            prior_read = v_prior["read_rate"]
            prior_core = v_prior["core_rate"]

            # 1. Subblock Out-of-Fold statistics (strictly excluding pid)
            blk_recs = [r for r in self.subblock_train_records.get(b_id, []) if r["id"] != pid]
            n_blk = float(len(blk_recs))
            c = self.bayes_c
            if n_blk > 0:
                sum_g = sum(r["gain"] for r in blk_recs)
                sum_r = sum(r["read"] for r in blk_recs)
                sum_c = sum(r["core"] for r in blk_recs)
                sb_gain = (sum_g + c * prior_gain) / (n_blk + c)
                sb_read = (sum_r + c * prior_read) / (n_blk + c)
                sb_core = (sum_c + c * prior_core) / (n_blk + c)
            else:
                sb_gain = prior_gain
                sb_read = prior_read
                sb_core = prior_core

            # 2. Same First-Author in Same (Venue, Year) Out-of-Fold Twin Signal (strictly excluding pid)
            fa_gain = sb_gain
            fa_read = sb_read
            fa_twin_flag = 0.0
            if fn:
                fa_recs = [r for r in self.fa_vy_train_records.get((v_str, yr_val, fn), []) if r["id"] != pid]
                if fa_recs:
                    n_fa = float(len(fa_recs))
                    sum_fa_g = sum(r["gain"] for r in fa_recs)
                    sum_fa_r = sum(r["read"] for r in fa_recs)
                    sum_fa_skip = sum(r["skip"] for r in fa_recs)
                    sum_fa_elite = sum(1.0 for r in fa_recs if r["label"] >= 3.0)
                    fa_gain = (sum_fa_g + 1.0 * sb_gain) / (n_fa + 1.0)
                    fa_read = (sum_fa_r + 1.0 * sb_read) / (n_fa + 1.0)
                    if sum_fa_skip == n_fa:
                        # 100% of same-first-author twins in this (venue, year) are Label=1 (e.g. id=756 & id=885!)
                        fa_twin_flag = -1.0
                    elif sum_fa_elite == n_fa:
                        # 100% of same-first-author twins in this (venue, year) are Label>=3 (e.g. id=811, 1302, 1405!)
                        fa_twin_flag = 1.0
                    elif sum_fa_r == n_fa:
                        fa_twin_flag = 0.5

            # 3. Strictly In-Block Bilateral ID Kernel Gains (radii Delta_id in {1, 2, 4, 8})
            # Never crosses block boundaries into another Workshop!
            radii = (1, 2, 4, 8)
            r_gains = []
            for rad in radii:
                in_rad = [r["gain"] for r in blk_recs if abs(r["id"] - pid) <= rad]
                if in_rad:
                    w_rad = float(len(in_rad))
                    r_gains.append((sum(in_rad) + 1.5 * sb_gain) / (w_rad + 1.5))
                else:
                    r_gains.append(sb_gain)

            # Exponential kernel read rate inside the same subblock
            if blk_recs:
                dists = np.array([abs(r["id"] - pid) for r in blk_recs], dtype=np.float64)
                kern_w = np.exp(-dists / 2.5)
                reads_vec = np.array([r["read"] for r in blk_recs], dtype=np.float64)
                kern_read = float((np.sum(kern_w * reads_vec) + 1.0 * sb_read) / (np.sum(kern_w) + 1.0))
            else:
                kern_read = sb_read

            feats[idx, 0] = float(sb_gain)
            feats[idx, 1] = float(sb_read)
            feats[idx, 2] = float(sb_core)
            feats[idx, 3] = float(fa_gain)
            feats[idx, 4] = float(fa_read)
            feats[idx, 5] = float(fa_twin_flag)
            feats[idx, 6] = float(r_gains[0])
            feats[idx, 7] = float(r_gains[1])
            feats[idx, 8] = float(r_gains[2])
            feats[idx, 9] = float(r_gains[3])
            feats[idx, 10] = float(kern_read)
            feats[idx, 11] = float(rel_pos)

        return feats
