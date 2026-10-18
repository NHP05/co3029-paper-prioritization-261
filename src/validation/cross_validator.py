"""Out-of-Fold Cross-Validation Engine, Multi-Tier Feature Pipeline Builder, and Ablation Study Runner."""

from __future__ import annotations

from typing import Any

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy import sparse

from src.data.preprocessor import DataPreprocessor
from src.features.clustering_miner import ClusteringMiner
from src.features.coauthorship_miner import CoauthorshipMiner
from src.features.sparse_tfidf import SparseTfidfExtractor
from src.features.target_encoder import OutOfFoldTargetEncoder
from src.features.text_embeddings import TextEmbeddingExtractor
from src.metrics.competition_metric import compute_competition_metric, optimize_threshold
from src.models.two_stage_pipeline import TwoStagePipeline
from src.utils.logger import get_logger
from src.utils.memory_manager import MemoryManager, release_memory
from src.utils.system_env import detect_hardware, load_all_configs, set_global_seed
from src.validation.splitters import MultiVariableStratifiedKFold


BASE_METADATA_COLS = [
    "year",
    "year_diff_from_max",
    "is_author_missing",
    "author_count",
    "title_char_len",
    "title_word_count",
    "title_has_colon",
    "title_has_question",
    "is_proceedings_volume",
    "is_proceedings_frontmatter",
    "is_invited_or_tutorial",
    "is_short_or_abstract",
    "has_core_asp_logic_kw",
    "kw_must_read_count",
    "kw_positive_ai_count",
    "kw_negative_skip_count",
    "kw_crypto_hw_count",
    "kw_vehicular_count",
    "net_domain_keyword_polarity",
    "is_semanticscholar_doi",
    "is_ceur_doi",
    "is_springer_doi",
    "is_ieee_doi",
    "is_acm_doi",
    "is_kr_doi",
    "doi_chapter_num",
    "doi_chapter_norm",
    "is_cavs_ieee",
    "is_cavs_2020",
    "is_kryptotag_or_crypto_hardware",
    "is_medical_kr4hc",
]


class CrossValidationEngine:
    """End-to-end feature assembly, 8-fold OOF validation, 100-bag Sim-298 simulation, and ablation study."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.seed: int = int(self.config.get("project", {}).get("seed", 42))
        set_global_seed(self.seed)
        self.logger = get_logger("co3029.cv_engine")
        self.hw = detect_hardware()

        self.preprocessor = DataPreprocessor(self.config)
        self.splitter = MultiVariableStratifiedKFold(self.config)
        self.tfidf_extractor = SparseTfidfExtractor(self.config)
        self.emb_extractor = TextEmbeddingExtractor(self.config)
        self.cluster_miner = ClusteringMiner(self.config)
        self.coauthor_miner = CoauthorshipMiner(self.config)
        self.target_encoder = OutOfFoldTargetEncoder(self.config)
        self.pipeline = TwoStagePipeline(self.config)

        self.train_proc_: pd.DataFrame | None = None
        self.test_proc_: pd.DataFrame | None = None
        self.X_train_tab_: pd.DataFrame | None = None
        self.X_test_tab_: pd.DataFrame | None = None
        self.X_train_sparse_: sparse.csr_matrix | None = None
        self.X_test_sparse_: sparse.csr_matrix | None = None
        self.folds_: list[tuple[np.ndarray, np.ndarray]] = []
        self.train_embeddings_: np.ndarray | None = None

    @staticmethod
    def _add_interaction_features(df_tab: pd.DataFrame) -> pd.DataFrame:
        out = df_tab.copy()
        if "polarity_delta_sim" in out.columns and "sparse_polarity_delta" in out.columns:
            out["inter_combined_polarity_delta"] = (
                0.50 * out["polarity_delta_sim"]
                + 0.25 * out.get("polarity_delta_sim_fine", out["polarity_delta_sim"])
                + 0.25 * out["sparse_polarity_delta"]
            ).astype(np.float32)

        if "sim_to_core_cluster" in out.columns and "te_venue_pos_rate" in out.columns:
            out["inter_sim_core_x_venue_pos"] = (
                out["sim_to_core_cluster"] * out["te_venue_pos_rate"]
            ).astype(np.float32)

        if "coauthor_max_conf_pos" in out.columns and "sparse_oof_prob_read" in out.columns:
            out["inter_coauthor_x_sparse_prob"] = (
                out["coauthor_max_conf_pos"] * out["sparse_oof_prob_read"]
            ).astype(np.float32)
            bi_pos = out.get("bilateral_pos_rate_s5", out["session_gauss_pos_rate"])
            out["inter_mean_read_signal"] = (
                0.34 * out["sparse_oof_prob_read"]
                + 0.20 * out["sparse_knn_pos_rate"]
                + 0.22 * out.get("coauthor_2hop_pos_rate", out["coauthor_max_conf_pos"])
                + 0.24 * bi_pos
            ).astype(np.float32)

        if (
            "sparse_oof_ordinal_expected_label" in out.columns
            and "coauthor_max_hist_label" in out.columns
        ):
            bi_lbl = out.get("bilateral_mean_label_s5", out["session_gauss_mean_label"])
            out["inter_expected_label_blend"] = (
                0.32 * out["sparse_oof_ordinal_expected_label"]
                + 0.24 * out["sparse_oof_exp_weighted_ridge"]
                + 0.20 * out.get("coauthor_2hop_mean_label", out["first_last_author_mean_label"])
                + 0.24 * bi_lbl
            ).astype(np.float32)

        if "sparse_oof_prob_core" in out.columns and "coauthor_max_conf_core" in out.columns:
            bi_core = out.get("bilateral_core_rate_s5", out["session_gauss_core_rate"])
            out["inter_core_probability_consensus"] = (
                0.36 * out["sparse_oof_prob_core"]
                + 0.22 * out["sparse_knn_core_rate"]
                + 0.20 * out.get("coauthor_2hop_core_rate", out["first_last_author_max_core"])
                + 0.22 * bi_core
            ).astype(np.float32)

        return out

    def build_features(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None
    ) -> tuple[
        pd.DataFrame,
        sparse.csr_matrix,
        pd.DataFrame | None,
        sparse.csr_matrix | None,
    ]:
        """Build multi-modal leak-free OOF features for train and consistent features for test."""
        with MemoryManager(tag="build_features", logger=self.logger):
            if test_df is not None:
                train_proc, test_proc = self.preprocessor.fit_transform(train_df, test_df)
            else:
                train_proc = self.preprocessor.fit_transform(train_df)
                test_proc = None

            self.train_proc_ = train_proc
            self.test_proc_ = test_proc

            y_train = train_proc["Label"].to_numpy(dtype=np.int32)
            venues_train = train_proc["venue"].to_numpy(dtype=str)
            dom_weights = self.pipeline.compute_domain_weights(venues_train, len(y_train))
            self.folds_ = self.splitter.split(train_proc)

            # 1. Sparse TF-IDF & SVD + Domain-Adapted OOF Ordinal/Weighted Linear & Sparse k-NN Stackers
            self.logger.info(
                "Extracting Sparse TF-IDF (word 1-3, char 3-5, subvenue/stem tokens, expanded authors)..."
            )
            self.tfidf_extractor.fit(train_proc, test_proc)
            X_tr_sp = self.tfidf_extractor.transform_sparse(train_proc)
            X_te_sp = (
                self.tfidf_extractor.transform_sparse(test_proc)
                if test_proc is not None
                else None
            )
            tr_svd_df = self.tfidf_extractor.transform_svd_dataframe(train_proc)
            te_svd_df = (
                self.tfidf_extractor.transform_svd_dataframe(test_proc)
                if test_proc is not None
                else None
            )
            tr_lin_meta, te_lin_meta = self.tfidf_extractor.compute_oof_and_test_linear_stack(
                X_tr_sp,
                y_train,
                X_te_sp,
                self.folds_,
                seed=self.seed,
                domain_weights=dom_weights,
            )

            # 2. Multi-Embedding Ensemble, Multi-Resolution OOF Probes, & Multi-Scale Clustering + GMM
            self.logger.info(
                "Extracting Multi-Backbone Scientific Embeddings, OOF Probes, & Multi-Scale K-Means + GMM Clustering..."
            )
            self.emb_extractor.fit(train_proc, test_proc)
            tr_embs = self.emb_extractor.transform(train_proc)
            te_embs = (
                self.emb_extractor.transform(test_proc)
                if test_proc is not None
                else None
            )
            self.train_embeddings_ = tr_embs
            if te_embs is not None:
                self.emb_extractor.save_cache(tr_embs, te_embs)

            tr_probe_df, te_probe_df = self.emb_extractor.compute_oof_and_test_embedding_probes(
                tr_embs, y_train, self.folds_, te_embs, sample_weights=dom_weights
            )
            tr_clust_df, te_clust_df = self.cluster_miner.fit_transform_oof(
                tr_embs, y_train, self.folds_, te_embs
            )

            # 3. Frequent Co-authorship Itemsets, Collaboration Graph (PageRank/HITS/2-Hop), & First/Last Author TE
            self.logger.info(
                "Mining FP-Growth Co-authorship Itemsets, Collaboration Graph (PageRank/HITS/2-Hop), & Author TE..."
            )
            tr_coauth_df, te_coauth_df = self.coauthor_miner.fit_transform_oof(
                train_proc, y_train, self.folds_, test_proc
            )

            # 4. Out-of-Fold Target Encoding, Exact DOI/Title Lookup, & Multi-Scale Bilateral ID + Volume Kernel
            self.logger.info(
                "Computing Out-of-Fold Target Encodings, Exact DOI Lookup, & Multi-Scale Bilateral ID + Volume Kernel..."
            )
            tr_te_df, te_te_df = self.target_encoder.fit_transform_oof(
                train_proc, y_train, self.folds_, test_proc
            )

            # 5. Concatenate all tabular feature blocks
            avail_meta_cols = [c for c in BASE_METADATA_COLS if c in train_proc.columns]
            tr_meta_base = train_proc[avail_meta_cols].reset_index(drop=True)
            X_tr_tab = pd.concat(
                [
                    tr_meta_base,
                    tr_te_df.reset_index(drop=True),
                    tr_coauth_df.reset_index(drop=True),
                    tr_clust_df.reset_index(drop=True),
                    tr_probe_df.reset_index(drop=True),
                    tr_lin_meta.reset_index(drop=True),
                    tr_svd_df.reset_index(drop=True),
                ],
                axis=1,
            )
            X_tr_tab = self._add_interaction_features(X_tr_tab)

            X_te_tab = None
            if test_proc is not None:
                assert (
                    te_te_df is not None
                    and te_coauth_df is not None
                    and te_clust_df is not None
                    and te_probe_df is not None
                    and te_lin_meta is not None
                    and te_svd_df is not None
                )
                te_meta_base = test_proc[avail_meta_cols].reset_index(drop=True)
                X_te_tab = pd.concat(
                    [
                        te_meta_base,
                        te_te_df.reset_index(drop=True),
                        te_coauth_df.reset_index(drop=True),
                        te_clust_df.reset_index(drop=True),
                        te_probe_df.reset_index(drop=True),
                        te_lin_meta.reset_index(drop=True),
                        te_svd_df.reset_index(drop=True),
                    ],
                    axis=1,
                )
                X_te_tab = self._add_interaction_features(X_te_tab)

            self.X_train_tab_ = X_tr_tab
            self.X_test_tab_ = X_te_tab
            self.X_train_sparse_ = X_tr_sp
            self.X_test_sparse_ = X_te_sp
            self.logger.info(
                f"Feature engineering complete: Tabular={X_tr_tab.shape[1]} cols, Sparse={X_tr_sp.shape[1]} cols."
            )
            return X_tr_tab, X_tr_sp, X_te_tab, X_te_sp

    def run_ablation_and_baselines(self) -> pd.DataFrame:
        """
        Evaluate single-method foundational baselines vs. the Upgraded Level-4 Two-Stage Hybrid Architecture
        on the exact same 8-fold Out-of-Fold split for the scientific report.
        """
        if self.train_proc_ is None or self.X_train_tab_ is None:
            raise RuntimeError("Call build_features before run_ablation_and_baselines.")

        ids = self.train_proc_["id"].to_numpy()
        y = self.train_proc_["Label"].to_numpy(dtype=np.int32)
        tab = self.X_train_tab_
        folds = self.folds_

        results: list[dict[str, Any]] = []

        def _eval_method(
            name: str,
            prob_vec: np.ndarray,
            rank_vec: np.ndarray,
            use_tau_opt: bool = True,
            precomputed_prio: np.ndarray | None = None,
            tau_display: float = 0.0,
        ) -> None:
            if precomputed_prio is not None:
                prio = precomputed_prio
                tau = tau_display
            elif use_tau_opt:
                tau, _ = optimize_threshold(
                    ids, y, prob_vec, rank_vec, tau_min=0.15, tau_max=0.85, tau_steps=71, folds=folds
                )
                prio = np.where(prob_vec >= tau, np.maximum(rank_vec, 1e-4), 0.0)
            else:
                tau = 0.0
                prio = np.maximum(rank_vec, 1e-4)

            fold_q, fold_r, fold_s = [], [], []
            for _, v_idx in folds:
                m = compute_competition_metric(ids[v_idx], y[v_idx], prio[v_idx])
                fold_q.append(m["Q"])
                fold_r.append(m["R"])
                fold_s.append(m["Score"])
            results.append(
                {
                    "Method": name,
                    "Optimal_Tau": round(float(tau), 4),
                    "CV_Mean_Q": round(float(np.mean(fold_q)), 4),
                    "CV_Mean_R": round(float(np.mean(fold_r)), 4),
                    "CV_Mean_Score": round(float(np.mean(fold_s)), 4),
                    "CV_Std_Score": round(float(np.std(fold_s)), 4),
                    "Zero_Priority_Rate": round(float(np.mean(prio <= 0.0)), 4),
                }
            )

        # Baseline 0: No Filtering
        _eval_method(
            "0. Baseline: Recommend All (No Gatekeeper, TF-IDF Ridge)",
            prob_vec=np.ones_like(y, dtype=np.float32),
            rank_vec=tab["sparse_oof_ridge_label"].to_numpy(),
            use_tau_opt=False,
        )

        # Foundational Method 1: Multi-Scale Polarity Clustering + GMM Only
        clust_prob = np.clip(
            0.40 * (tab["polarity_delta_sim"].to_numpy() + 0.5)
            + 0.30 * tab["gmm_expected_pos_rate"].to_numpy()
            + 0.30 * tab["knn_sem_pos_rate_k20"].to_numpy(),
            0.0,
            1.0,
        )
        clust_rank = 1.0 + 4.0 * np.clip(
            0.45 * tab["knn_sem_mean_label_k20"].to_numpy() / 5.0
            + 0.30 * (tab["gmm_expected_label"].to_numpy() - 1.0) / 4.0
            + 0.25 * (tab["polarity_delta_sim"].to_numpy() + 0.5),
            0.0,
            1.0,
        )
        _eval_method(
            "1. Clustering Only (Multi-Scale K-Means + GMM + Cosine k-NN)",
            prob_vec=clust_prob,
            rank_vec=clust_rank,
            use_tau_opt=True,
        )

        # Foundational Method 2: FP-Growth Co-authorship Itemsets + Collaboration Graph (PageRank/2-Hop)
        coauth_prob = (
            0.45 * tab["coauthor_max_conf_pos"].to_numpy()
            + 0.30 * tab["coauthor_2hop_pos_rate"].to_numpy()
            + 0.25 * tab["first_author_te_pos_rate"].to_numpy()
        )
        coauth_rank = (
            0.45 * tab["coauthor_max_hist_label"].to_numpy()
            + 0.30 * tab["coauthor_2hop_mean_label"].to_numpy()
            + 0.25 * tab["first_last_author_mean_label"].to_numpy()
        )
        _eval_method(
            "2. Itemset & Graph Mining Only (FP-Growth + PageRank/2-Hop + Author TE)",
            prob_vec=coauth_prob,
            rank_vec=coauth_rank,
            use_tau_opt=True,
        )

        # Foundational Method 3: Classification Only (Sparse TF-IDF + CORAL Ordinal Stack)
        lr_prob = tab["sparse_oof_prob_read"].to_numpy()
        lr_rank = tab["sparse_oof_ordinal_expected_label"].to_numpy()
        _eval_method(
            "3. Classification Only (TF-IDF CORAL Ordinal Logistic Stack)",
            prob_vec=lr_prob,
            rank_vec=lr_rank,
            use_tau_opt=True,
        )

        # Foundational Method 4: Regression Only (Asymmetric Exp-Weighted Ridge + Threshold)
        ridge_lbl = (
            0.5 * tab["sparse_oof_ridge_label"].to_numpy()
            + 0.5 * tab["sparse_oof_exp_weighted_ridge"].to_numpy()
        )
        ridge_prob = np.clip((ridge_lbl - 1.0) / 4.0, 0.0, 1.0)
        _eval_method(
            "4. Regression Only (Asymmetric Exp-Weighted Ridge + Threshold)",
            prob_vec=ridge_prob,
            rank_vec=ridge_lbl,
            use_tau_opt=True,
        )

        # Proposed Method 5: Level-4 Two-Stage Hybrid (Forensics + LambdaMART + RankNet + MBR + Prior-Anchored tau*)
        if self.pipeline.oof_predictions_ is not None:
            oof_df = self.pipeline.oof_predictions_
            _eval_method(
                "5. Level-4 Two-Stage Hybrid (MBR + LambdaMART + RankNet + Prior-Anchored tau*)",
                prob_vec=oof_df["unified_prob"].to_numpy(),
                rank_vec=oof_df["raw_priority"].to_numpy(),
                use_tau_opt=False,
                precomputed_prio=oof_df["priority"].to_numpy(),
                tau_display=self.pipeline.optimal_tau_,
            )

        return pd.DataFrame(results)

    def run_cv(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None
    ) -> dict[str, Any]:
        """Execute full Local Cross-Validation pipeline, 100-bag Sim-298 evaluation, and ablation study."""
        X_tr_tab, X_tr_sp, _, _ = self.build_features(train_df, test_df)
        assert self.train_proc_ is not None
        ids = self.train_proc_["id"].to_numpy()
        y = self.train_proc_["Label"].to_numpy(dtype=np.int32)
        venues = self.train_proc_["venue"].to_numpy()

        sim_indices_list = self.splitter.sample_public_private_splits(
            self.train_proc_, n_simulations=self.splitter.n_simulations
        )

        self.logger.info(
            f"Running {len(self.folds_)}-Fold Stratified Cross-Validation for Level-4 Two-Stage Architecture..."
        )
        cv_res = self.pipeline.fit_cv(
            ids,
            X_tr_tab,
            y,
            self.folds_,
            X_tr_sp,
            venues=venues,
            sim_subsets=sim_indices_list,
        )

        # Parallel evaluation of 100 Monte Carlo Sim-298 Public/Private splits
        oof_prio = cv_res["oof_df"]["priority"].to_numpy()
        n_workers = max(1, min(8, self.hw["num_workers"]))
        sim_metrics = Parallel(n_jobs=n_workers, prefer="threads")(
            delayed(compute_competition_metric)(ids[idx_sub], y[idx_sub], oof_prio[idx_sub])
            for idx_sub in sim_indices_list
        )
        sim_qs = [m["Q"] for m in sim_metrics]
        sim_rs = [m["R"] for m in sim_metrics]
        sim_scores = [m["Score"] for m in sim_metrics]

        cv_res["sim298_mean_Q"] = float(np.mean(sim_qs))
        cv_res["sim298_std_Q"] = float(np.std(sim_qs))
        cv_res["sim298_mean_R"] = float(np.mean(sim_rs))
        cv_res["sim298_std_R"] = float(np.std(sim_rs))
        cv_res["sim298_mean_Score"] = float(np.mean(sim_scores))
        cv_res["sim298_std_Score"] = float(np.std(sim_scores))

        ablation_df = self.run_ablation_and_baselines()
        cv_res["ablation_df"] = ablation_df
        release_memory()

        non_iclp_m = cv_res.get("non_iclp_metrics", cv_res["overall_metrics"])
        self.logger.info(
            f"CV Complete | Global tau*={cv_res['optimal_tau']:.4f} | Venue taus={cv_res['venue_taus']} | "
            f"Best alpha={cv_res['best_alpha']:.2f} | "
            f"8-Fold Q={cv_res['fold_mean_Q']:.4f}, R={cv_res['fold_mean_R']:.4f}, "
            f"Score={cv_res['fold_mean_Score']:.4f} (+/-{cv_res['fold_std_Score']:.4f}) | "
            f"Non-ICLP Score={non_iclp_m['Score']:.4f} | "
            f"Sim-298 Score={cv_res['sim298_mean_Score']:.4f} (+/-{cv_res['sim298_std_Score']:.4f})"
        )
        return cv_res
