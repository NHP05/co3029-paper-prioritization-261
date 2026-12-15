# Session 23 · Paper recommendation audit

**mixed_unified** kept 332 of 596 papers (55.70%). Kaggle scores are unknown. SHA-256 `2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17`.

## 1. Error discovery

Within each venue, the 60 highest-scoring negatives and lowest-scoring ratings 4–5 are compared with the other papers of the same label group. The score is the mean S18 and reconstructed S21 out-of-fold worth probability. These contrasts are descriptive.

| Slice | Title term | Hits / 60 | Other n | Comparison | New features |
| --- | --- | --- | --- | --- | --- |
| lics_main_FP | order | 14 | 212 | max_auth_h_index 31.5333 vs 25.2453 | Order, definability, smoothed author and hard-negative margins |
| lics_main_FN | markov | 4 | 6 | ref_count 33.0333 vs 52.5 | Markov, proof and calculus indicators, full-dimensional neighbors |
| cav_main_FP | learning | 6 | 189 | has_arxiv 0.5167 vs 0.3016 | ArXiv category, neural security vs verification, official section |
| cav_main_FN | synthesis | 10 | 31 | cited_ai_ml_venue_ratio 0.0833 vs 0.247 | Synthesis, tools, control and two-head citation diffusion |

Only six high-rated LICS papers fall outside its 60-row slice. See wp1_error_discovery.json for the individual titles, global slices and full feature contrasts.

## 2. Model leaderboard

Metrics use 1,781 eligible train papers. Each of 1,000 seeded draws selects 596 papers, keeps the best 328 by μ + 0.628p, then scores two disjoint 298-paper halves in descending μ order. Conditional ρ uses positive papers only. The last column is the correlation of expected gain with S21. Times sum fold wall times, including overlapping jobs. Stage 2 adds nine frozen-encoder probe groups and disagreement, with no legacy features.

| Model · stage | AUC | Cond ρ | Mean | P10 | Author mean | Author AUC | Seconds | ρ S21 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM 1 | 0.76892 | 0.53456 | 0.59095 | 0.56279 | 0.59013 | 0.76053 | 157 | 0.85830 |
| LightGBM 2 | 0.77237 | 0.54066 | 0.59407 | 0.56772 | 0.59398 | 0.76441 | 148 | 0.86611 |
| XGBoost 1 | 0.77212 | 0.53443 | 0.59110 | 0.56328 | 0.59347 | 0.76364 | 123 | 0.85719 |
| XGBoost 2 | 0.77672 | 0.54027 | 0.59680 | 0.56898 | 0.59302 | 0.76533 | 124 | 0.86425 |
| CatBoost 1 | 0.76674 | 0.53827 | 0.58943 | 0.56217 | 0.58969 | 0.75583 | 508 | 0.85342 |
| CatBoost 2 | 0.75985 | 0.54074 | 0.58742 | 0.55964 | 0.59060 | 0.76231 | 527 | 0.85811 |
| Full kernel 1 | 0.78050 | 0.54237 | 0.59972 | 0.57331 | 0.59557 | 0.76447 | 133 | 0.87277 |
| Full kernel 2 | 0.78018 | 0.54339 | 0.60322 | 0.57709 | 0.59609 | 0.76413 | 134 | 0.87387 |
| Gated MLP 1 | 0.76299 | 0.51770 | 0.59001 | 0.56239 | 0.57838 | 0.74577 | 209 | 0.83520 |
| Gated MLP 2 | 0.76421 | 0.52640 | 0.59449 | 0.56673 | 0.58226 | 0.74755 | 183 | 0.84332 |
| TabICL v2 1 | 0.77229 | 0.53684 | 0.59428 | 0.56631 | 0.59158 | 0.76485 | 389 | 0.86752 |
| TabICL v2 2 | 0.77579 | 0.54017 | 0.59795 | 0.56976 | 0.59446 | 0.76608 | 389 | 0.87372 |
| Contrastive kernel 1 | 0.77403 | 0.50852 | 0.59774 | 0.57032 | 0.59546 | 0.75828 | 79 | 0.85048 |
| dual  | 0.78243 | 0.54818 | 0.59946 | 0.57194 | 0.59724 | 0.76863 | — | 0.88540 |
| unified  | 0.78047 | 0.55017 | 0.60063 | 0.57390 | 0.59592 | 0.76586 | — | 0.88489 |

Fold 0 pilots used two trainable transformer blocks over pooled contextual states, bfloat16, a cosine schedule, multiple dropouts and averaging the last two epochs. The 0.785 cutoff stopped every pilot. There are no full-fold estimates for those encoders.

| Pilot | Fold 0 AUC | Seconds | Outcome |
| --- | --- | --- | --- |
| specter | 0.74767 | 26 | Stopped |
| e5 | 0.70089 | 42 | Stopped |
| arctic | 0.67007 | 38 | Stopped |
| ce | 0.69482 | 36 | Stopped |

Five original encoders enter only after the strict predictions are complete. Each gets 16% and the new stack gets 20% on the logit scale. Only two encoders have historical author predictions. Applying the current author identifiers to the old folds reveals 777 validation rows sharing an author with training. The mixed blend therefore has no comparable author score. Regrouped fold 0 is diagnostic only.

| Legacy encoder | Original OOF AUC | Regrouped fold 0 | Original author AUC |
| --- | --- | --- | --- |
| ft_bge_large_v5_compact_swa | 0.81050 | 0.73662 | — |
| ft_bge_large_v3 | 0.80983 | 0.72138 | — |
| ft_cross_encoder_persona_bge_v5 | 0.80759 | 0.74089 | — |
| ft_ce_pair_persona_bgem3_v11_v4_3seed | 0.81819 | 0.74709 | 0.81631 |
| ft_ce_rag_exemplar_bgem3_v12 | 0.80879 | 0.72409 | 0.80444 |

## 3. Two heads and selection

Strict folds exclude duplicates. Author validation additionally excludes connected authors. Five inner groups generate training features and excluding each pair of inner groups prevents meta-validation labels from entering inner training features. Text vocabularies, itemsets, frozen views and graph edges use visible unlabeled metadata from both splits. Only training references supply label statistics.

Maximum feature and meta label perturbations were zero. The largest reported stage-2 coefficient share was 0.3369. Year offsets affect LPNMR alone.

LightGBM stage 1 compares a weight of 0.5 for training IDs below 713 with excluding those IDs from CAV and LICS fits. The table averages inner binary log loss over the ten clean folds before blending venue specialists. Lower is better. Exclusion slightly increased loss for both venues. KR and LPNMR retain weight 0.5.

| Venue | Weight 0.5 | Weight 0 | Mean specialist weight |
| --- | --- | --- | --- |
| LICS | 0.65099 | 0.65104 | 0.13500 |
| CAV | 0.58699 | 0.58727 | 0.12500 |

The final ranking uses unshifted expected gain. The selection search compares gamma prefixes and fixed-point candidates, testing every size from 321 to 332. It estimates the nonlinear expectation by Monte Carlo. This is a finite search, with no global optimality guarantee. The μ-only and κ = 1.06 references choose unconstrained prefix sizes, so the gains include any effect of the size constraint.

| Split | Head | AUC | CalLL | Q | Recall | Mean | P10 | μ only | κ | Δ μ | Δ κ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | dual | 0.78243 | 1.20717 | 0.51645 | 0.71537 | 0.59937 | 0.57186 | 0.60470 | 0.60271 | -0.00534 | -0.00334 |
| clean | unified | 0.78047 | 1.20823 | 0.51783 | 0.71608 | 0.60054 | 0.57337 | 0.60458 | 0.60326 | -0.00405 | -0.00272 |
| mixed | dual | 0.82867 | 1.13659 | 0.54048 | 0.75279 | 0.62875 | 0.60392 | 0.62938 | 0.63027 | -0.00063 | -0.00152 |
| mixed | unified | 0.82840 | 1.13661 | 0.54022 | 0.75168 | 0.62819 | 0.60304 | 0.62907 | 0.62948 | -0.00088 | -0.00129 |

Dual minus unified (clean) -0.00117. Dual minus unified (mixed) +0.00056.

Holding the size band constant gives the following paired comparison. The search gains very little on clean unified rows and trails both references on mixed rows. These small differences do not establish a reliable improvement.

| Split | Head | μ in band | κ in band | Search | Δ μ | Δ κ |
| --- | --- | --- | --- | --- | --- | --- |
| clean | dual | 0.59897 | 0.59899 | 0.59937 | 0.00039 | 0.00038 |
| clean | unified | 0.60051 | 0.60048 | 0.60054 | 0.00003 | 0.00006 |
| mixed | dual | 0.62919 | 0.62922 | 0.62875 | -0.00044 | -0.00047 |
| mixed | unified | 0.62882 | 0.62884 | 0.62819 | -0.00063 | -0.00065 |

Unified wins clean Mean and P10. Dual wins clean AUC and CalLL. To break this tie the selection score uses clean Mean + 0.50 × P10 + 0.35 × AUC − 0.50 × CalLL + 0.25 × author Mean. Unified scores 0.705360 and dual scores 0.704897. Mixed validation does not choose the head. Only candidates passing all file checks qualify. Alpha affects membership only. The simulated hidden split and ratings use common random draws across alternatives, with 24 draws per validation sample and 8,192 for the test set.

| Finalist | Alpha | Gamma | Kept | MC estimate | Guards |
| --- | --- | --- | --- | --- | --- |
| mixed_unified | 0.00000 | 0.80000 | 332 | 0.61990 | True |
| mixed_unified | 0.15000 | 0.62800 | 332 | 0.61990 | True |
| mixed_unified | 0.25000 | 0.62800 | 332 | 0.61990 | True |
| mixed_dual | 0.00000 | 0.62800 | 332 | 0.62249 | True |
| mixed_dual | 0.15000 | 0.80000 | 332 | 0.62250 | True |
| mixed_dual | 0.25000 | 0.62800 | 332 | 0.62250 | True |

## 4. Historical progression

Archived validation protocols vary. The mixed estimates pool row-level out-of-fold predictions from different splits. The historical models did not exclude each whole S23 fold, so only the strict row measures clean validation. Historical public scores are supplied project records. We reconstructed the S16 hedge from the original pure data mining pool and verified its AUC and log loss. Dashes mark unavailable metrics, including missing S13 archives and S22 conditional predictions.

| Version | Public | AUC | Cond ρ | Mean | P10 | CalLL | Author mean | cav | kr | lics | lpnmr | Kept | Ranks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S13H | 0.66876 | 0.83286 | — | 0.62787 | 0.60230 | 1.12461 | — | — | — | — | — | 54.53% | 25, 47, 14, 17, 18, 11, 60 |
| S16H | 0.66810 | 0.83171 | 0.59717 | 0.63299 | 0.60814 | 1.12571 | 0.62792 | 0.82475 | 0.85817 | 0.76687 | 0.94085 | 54.87% | 20, 52, 13, 18, 16, 10, 64 |
| S21P | 0.66732 | 0.83778 | 0.59735 | 0.62942 | 0.60445 | 1.11974 | 0.62550 | 0.82593 | 0.86652 | 0.77431 | 0.94987 | 54.53% | 36, 50, 13, 31, 17, 8, 59 |
| S22 | 0.66224 | 0.83557 | — | 0.63135 | 0.60658 | 1.12260 | 0.62555 | 0.82349 | 0.86624 | 0.77110 | 0.95038 | 55.37% | 37, 50, 13, 36, 20, 8, 58 |
| S23 strict | — | 0.78047 | 0.55017 | 0.60054 | 0.57337 | 1.20823 | 0.59635 | 0.76670 | 0.82486 | 0.68803 | 0.88521 | — | — |
| S23 mixed | — | 0.82840 | 0.59974 | 0.62819 | 0.60304 | 1.13661 | — | 0.80996 | 0.86770 | 0.76594 | 0.93434 | 55.70% | 54, 43, 20, 47, 30, 7, 53 |

Monitored IDs in order are 1747, 1925, 1627, 1837, 1710, 1648, 751. The group includes KR paper 751. ID 1372 ranks 131 and ID 1626 ranks 6. All 16 headers have zero priority.

## 5. Membership and top 60

The six flagged S22 cases have no known ground truth. These are prediction changes only.

The last included paper has utility 0.72814. The margin is the difference from this threshold before ranking. No paper was added or removed manually.

| ID | Venue | Paper | S16H | S21P | S22 | S23 | Worth | Cond gain | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1964 | cav | Reachability Analysis for AWS-Based Networks. | — | — | 317 | 323 | 0.60047 | 0.42175 | 0.00549 |
| 2437 | lics | Equivalence and Conditional Independence in Atomic Sheaf Logic. | — | — | 330 | — | 0.58768 | 0.40394 | -0.02061 |
| 2205 | cav | Program Verification Under Weak Memory Consistency Using Separation Logic. | — | — | 318 | — | 0.58737 | 0.40857 | -0.01826 |
| 1791 | cav | Summing up Smart Transitions. | — | — | 327 | 325 | 0.61581 | 0.40648 | 0.01482 |
| 2305 | lics | Learning Weighted Automata over Number Rings, Concretely and Categorically. | — | — | 329 | — | 0.59913 | 0.39301 | -0.01337 |
| 2161 | cav | Syntax-Guided Optimal Synthesis for Chemical Reaction Networks. | — | — | 312 | 289 | 0.66199 | 0.44129 | 0.09359 |

### Relative to S21P · 16 added, 9 dropped

IDs 1737, 1282 entered the top 60. IDs 1007, 1803 left the top 60.

| Change | ID | Venue | Paper | S16H | S21P | S22 | S23 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Added | 2161 | cav | Syntax-Guided Optimal Synthesis for Chemical Reaction Networks. | — | — | 312 | 289 |
| Added | 1178 | kr | DATA - Differential Address Trace Analysis. | — | — | — | 290 |
| Added | 1778 | cav | Pre-deployment Security Assessment for Cloud Services Through Semantic Reasoning. | — | — | — | 295 |
| Added | 2693 | lics | A tale of intersection types. | — | — | — | 297 |
| Added | 1368 | lpnmr | A Sequent-Type Calculus for Three-Valued Default Logic, Or: Tweety Meets Quartum Non Datur. | — | — | — | 307 |
| Added | 3005 | lics | Data Communicating Processes with Unreliable Channels. | — | — | — | 312 |
| Added | 2188 | cav | Cutoff Bounds for Consensus Algorithms. | — | — | — | 313 |
| Added | 2900 | lics | Logical paradoxes in quantum computation. | — | — | — | 316 |
| Added | 1988 | cav | Quantified Invariants via Syntax-Guided Synthesis. | 327 | — | — | 318 |
| Added | 800 | kr | A Minimal Deductive System for RDFS with Negative Statements. | 313 | — | — | 319 |
| Added | 1964 | cav | Reachability Analysis for AWS-Based Networks. | — | — | 317 | 323 |
| Added | 1791 | cav | Summing up Smart Transitions. | — | — | 327 | 325 |
| Added | 2269 | cav | A SAT-Based Counterexample Guided Method for Unbounded Synthesis. | — | — | — | 328 |
| Added | 2409 | lics | Declassification Policy for Program Complexity Analysis. | — | — | — | 329 |
| Added | 3008 | lics | The algebraic dichotomy conjecture for infinite domain Constraint Satisfaction Problems. | — | — | — | 331 |
| Added | 2346 | lics | Initial Algebra Correspondence under Reachability Conditions. | — | — | — | 332 |
| Dropped | 1126 | kr | golog++ : An Integrative System Design. | 264 | 279 | 294 | — |
| Dropped | 2829 | lics | Definable decompositions for graphs of bounded linear cliquewidth. | 280 | 282 | 299 | — |
| Dropped | 1050 | kr | Variable Elimination for DLP-Functions. | 314 | 300 | 310 | — |
| Dropped | 1699 | cav | Local Search for SMT on Linear Integer Arithmetic. | 300 | 303 | 304 | — |
| Dropped | 1013 | kr | Design and Analysis of Cryptographic Algorithms for Authentication. | 299 | 307 | 319 | — |
| Dropped | 912 | kr | Ordinal Polymatrix Games with Incomplete Information. | 305 | 318 | 320 | — |
| Dropped | 849 | kr | Abduction in EL via Translation to FOL. | 304 | 319 | 326 | — |
| Dropped | 2524 | lics | Identity Testing for Radical Expressions. | 315 | 320 | 328 | — |
| Dropped | 1586 | cav | Formalizing Automated Market Makers in the Lean 4 Theorem Prover. | 307 | 321 | 313 | — |

### Union of the S23 and S21P top 60

| ID | Venue | Paper | S16H | S21P | S22 | S23 |
| --- | --- | --- | --- | --- | --- | --- |
| 979 | kr | Explainable Planning Using Answer Set Programming. | 2 | 2 | 2 | 1 |
| 1343 | lpnmr | xASP: An Explanation Generation System for Answer Set Programming. | 1 | 1 | 1 | 2 |
| 1700 | cav | Neural Network Robustness as a Verification Property: A Principled Case Study. | 5 | 5 | 5 | 3 |
| 1877 | cav | An Abstraction-Based Framework for Neural Network Verification. | 3 | 3 | 3 | 4 |
| 1393 | lpnmr | Backdoor Trees for Answer Set Programming. | 7 | 10 | 10 | 5 |
| 1626 | cav | The Vehicle Tutorial: Neural Network Verification with Vehicle. | 4 | 4 | 4 | 6 |
| 1648 | cav | NNV 2.0: The Neural Network Verification Tool. | 10 | 8 | 8 | 7 |
| 1920 | cav | Verification of Deep Convolutional Neural Networks Using ImageStars. | 6 | 6 | 7 | 8 |
| 1185 | kr | The Ultimate Guide to Forgetting in Answer Set Programming. | 8 | 7 | 6 | 9 |
| 1305 | lpnmr | Statistical Statements in Probabilistic Logic Programming. | 14 | 9 | 9 | 10 |
| 1083 | kr | Knowledge-Based Transfer Learning Explanation. | 15 | 14 | 11 | 11 |
| 1082 | kr | A General Approach to Reasoning with Probabilities - Extended Abstract. | 42 | 30 | 25 | 12 |
| 1419 | lpnmr | Answer Set Programming with Graded Modality. | 33 | 37 | 31 | 13 |
| 1405 | lpnmr | Answer Set Programs with Queries over Subprograms. | 26 | 32 | 28 | 14 |
| 911 | kr | Answer Set Programming with Composed Predicate Names. | 29 | 21 | 21 | 15 |
| 1337 | lpnmr | Pinpointing Axioms in Ontologies via ASP. | 24 | 16 | 16 | 16 |
| 1921 | cav | NNV: The Neural Network Verification Tool for Deep Neural Networks and Learning-Enabled Cyber-Physical Systems. | 12 | 12 | 14 | 17 |
| 1407 | lpnmr | moviola: Interpreting Dynamic Logic Programs via Multi-shot Answer Set Programming. | 27 | 29 | 29 | 18 |
| 903 | kr | An Evolutionary Algorithm for Rule Learning over Knowledge Graphs. | 32 | 26 | 27 | 19 |
| 1627 | cav | Supporting Standardization of Neural Networks Verification with VNNLIB and CoCoNet. | 13 | 13 | 13 | 20 |
| 1342 | lpnmr | Towards Causality-Based Conflict Resolution in Answer Set Programs. | 23 | 20 | 19 | 21 |
| 1717 | cav | Shared Certificates for Neural Network Verification. | 17 | 15 | 15 | 22 |
| 1143 | kr | Omission-Based Abstraction for Answer Set Programs. | 9 | 11 | 12 | 23 |
| 1395 | lpnmr | The Design of the Seventh Answer Set Programming Competition. | 11 | 18 | 17 | 24 |
| 1733 | cav | Self-correcting Neural Networks for Safe Classification. | 22 | 23 | 23 | 25 |
| 899 | kr | Augmenting Logic-based Knowledge Graphs: The Case of Company Graphs. | 21 | 22 | 22 | 26 |
| 989 | kr | Neuro-Symbolic Probabilistic Argumentation Machines. | 41 | 35 | 34 | 27 |
| 1102 | kr | From Knowledge Graph Embedding to Ontology Embedding? An Analysis of the Compatibility between Vector Space Representations and Rules. | 19 | 19 | 18 | 28 |
| 1302 | lpnmr | Modal Logic S5 in Answer Set Programming with Lazy Creation of Worlds. | 31 | 24 | 24 | 29 |
| 1710 | cav | Neural Networks in Imandra: Matrix Representation as a Verification Choice. | 16 | 17 | 20 | 30 |
| 1006 | kr | Local vs. Global Interpretability of Machine Learning Models in Type 2 Diabetes Mellitus Screening. | 35 | 34 | 32 | 31 |
| 910 | kr | Explainable Acceptance in Probabilistic Abstract Argumentation: Complexity and Approximation. | 37 | 28 | 35 | 32 |
| 1003 | kr | An Explainable Approach of Inferring Potential Medication Effects from Social Media Data. | 44 | 44 | 43 | 33 |
| 1313 | lpnmr | Metric Temporal Answer Set Programming over Timed Traces. | 28 | 25 | 26 | 34 |
| 1835 | cav | Robustness Verification of Semantic Segmentation Neural Networks Using Relaxed Reachability. | 25 | 27 | 33 | 35 |
| 1087 | kr | Argumentation for Explainable Reasoning with Conflicting Medical Recommendations. | 51 | 42 | 44 | 36 |
| 3035 | lics | Unifying Logical and Statistical AI. | 50 | 40 | 40 | 37 |
| 1264 | kr | Generating Conflict-Free Treatments for Patients with Comorbidity Using Answer Set Programming. | 56 | 52 | 48 | 38 |
| 1207 | kr | Negation Without Negation in Probabilistic Logic Programming. | 30 | 33 | 30 | 39 |
| 765 | kr | Faithful Approaches to Rule Learning. | 49 | 47 | 42 | 40 |
| 3079 | lics | Reasoning about Recursive Probabilistic Programs. | 43 | 43 | 45 | 41 |
| 1074 | kr | Towards Lazy Grounding with Lazy Normalization in Answer-Set Programming - Extended Abstract. | 34 | 39 | 38 | 42 |
| 1925 | cav | Systematic Generation of Diverse Benchmarks for DNN Verification. | 52 | 50 | 50 | 43 |
| 959 | kr | Reasoning with Inconsistent Knowledge using the Epistemic Approach to Probabilistic Argumentation. | 46 | 48 | 46 | 44 |
| 2424 | lics | A Nominal Approach to Probabilistic Separation Logic. | 38 | 45 | 47 | 45 |
| 1330 | lpnmr | State Transition in Multi-agent Epistemic Domains Using Answer Set Programming. | 40 | 38 | 39 | 46 |
| 1837 | cav | NNrepair: Constraint-Based Repair of Neural Network Classifiers. | 18 | 31 | 36 | 47 |
| 1678 | cav | QEBVerif: Quantization Error Bound Verification of Neural Networks. | 39 | 41 | 41 | 48 |
| 1296 | lpnmr | ASP-Based Large Neighborhood Prioritized Search for Course Timetabling. | 55 | 57 | 57 | 49 |
| 991 | kr | A Semantic Perspective on Omission Abstraction in ASP. | 47 | 51 | 51 | 50 |
| 767 | kr | ALASPO: An Adaptive Large-Neighbourhood ASP Optimiser. | 54 | 54 | 54 | 51 |
| 1378 | lpnmr | catnap: Generating Test Suites of Constrained Combinatorial Testing with Answer Set Programming. | 48 | 60 | 59 | 52 |
| 751 | kr | Embed2Sym - Scalable Neuro-Symbolic Reasoning via Clustered Embeddings. | 64 | 59 | 58 | 53 |
| 1747 | cav | VPN: Verification of Poisoning in Neural Networks. | 20 | 36 | 37 | 54 |
| 2258 | cav | PSI: Exact Symbolic Inference for Probabilistic Programs. | 36 | 46 | 49 | 55 |
| 1737 | cav | CEG4N: Counter-Example Guided Neural Network Quantization Refinement. | 66 | 62 | 61 | 56 |
| 2206 | cav | Logical Clustering and Learning for Time-Series Data. | 53 | 55 | 56 | 57 |
| 1317 | lpnmr | Epistemic Logic Programs: A Study of Some Properties. | 59 | 49 | 52 | 58 |
| 1282 | lpnmr | Reasoning and Explanation Generation in Ad Hoc Collaboration Between Humans and Embodied AI. | 71 | 74 | 70 | 59 |
| 908 | kr | Reasoning with Contextual Knowledge and Influence Diagrams. | 60 | 58 | 60 | 60 |
| 1803 | cav | Verisig 2.0: Verification of Neural Network Controllers Using Taylor Model Preconditioning. | 57 | 56 | 55 | 61 |
| 1007 | kr | Deep Learning for Haemodialysis Time Series Classification. | 45 | 53 | 53 | 63 |

### Relative to S16H · 23 added, 18 dropped

IDs 751, 1737, 1282 entered the top 60. IDs 1007, 1803, 1757 left the top 60.

| Change | ID | Venue | Paper | S16H | S21P | S22 | S23 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Added | 1615 | cav | Automated Analyses of IOT Event Monitoring Systems. | — | 299 | 285 | 213 |
| Added | 2062 | cav | Alternative Intersection Designs with Connected and Automated Vehicle. | — | 262 | 249 | 239 |
| Added | 1736 | cav | A Cascade of Checkers for Run-time Certification of Local Robustness. | — | 286 | 278 | 267 |
| Added | 3028 | lics | Games with bound guess actions. | — | 310 | 311 | 274 |
| Added | 1908 | cav | STMC: Statistical Model Checker with Stratified and Antithetic Sampling. | — | 304 | 298 | 275 |
| Added | 884 | kr | Projective Beth Definability and Craig Interpolation for Relational Query Optimization (Material to Accompany Invited Talk). | — | 302 | 292 | 276 |
| Added | 2161 | cav | Syntax-Guided Optimal Synthesis for Chemical Reaction Networks. | — | — | 312 | 289 |
| Added | 1178 | kr | DATA - Differential Address Trace Analysis. | — | — | — | 290 |
| Added | 1778 | cav | Pre-deployment Security Assessment for Cloud Services Through Semantic Reasoning. | — | — | — | 295 |
| Added | 2693 | lics | A tale of intersection types. | — | — | — | 297 |
| Added | 2847 | lics | Work Analysis with Resource-Aware Session Types. | — | 323 | — | 299 |
| Added | 1993 | cav | Numerically-Robust Inductive Proof Rules for Continuous Dynamical Systems. | — | 315 | 315 | 303 |
| Added | 1368 | lpnmr | A Sequent-Type Calculus for Three-Valued Default Logic, Or: Tweety Meets Quartum Non Datur. | — | — | — | 307 |
| Added | 1329 | lpnmr | Semantics for Conditional Literals via the SM Operator. | — | 252 | 258 | 311 |
| Added | 3005 | lics | Data Communicating Processes with Unreliable Channels. | — | — | — | 312 |
| Added | 2188 | cav | Cutoff Bounds for Consensus Algorithms. | — | — | — | 313 |
| Added | 2900 | lics | Logical paradoxes in quantum computation. | — | — | — | 316 |
| Added | 1964 | cav | Reachability Analysis for AWS-Based Networks. | — | — | 317 | 323 |
| Added | 1791 | cav | Summing up Smart Transitions. | — | — | 327 | 325 |
| Added | 2269 | cav | A SAT-Based Counterexample Guided Method for Unbounded Synthesis. | — | — | — | 328 |
| Added | 2409 | lics | Declassification Policy for Program Complexity Analysis. | — | — | — | 329 |
| Added | 3008 | lics | The algebraic dichotomy conjecture for infinite domain Constraint Satisfaction Problems. | — | — | — | 331 |
| Added | 2346 | lics | Initial Algebra Correspondence under Reachability Conditions. | — | — | — | 332 |
| Dropped | 1126 | kr | golog++ : An Integrative System Design. | 264 | 279 | 294 | — |
| Dropped | 2829 | lics | Definable decompositions for graphs of bounded linear cliquewidth. | 280 | 282 | 299 | — |
| Dropped | 1013 | kr | Design and Analysis of Cryptographic Algorithms for Authentication. | 299 | 307 | 319 | — |
| Dropped | 1699 | cav | Local Search for SMT on Linear Integer Arithmetic. | 300 | 303 | 304 | — |
| Dropped | 849 | kr | Abduction in EL via Translation to FOL. | 304 | 319 | 326 | — |
| Dropped | 912 | kr | Ordinal Polymatrix Games with Incomplete Information. | 305 | 318 | 320 | — |
| Dropped | 1586 | cav | Formalizing Automated Market Makers in the Lean 4 Theorem Prover. | 307 | 321 | 313 | — |
| Dropped | 1556 | cav | From Clauses to Klauses. | 308 | — | — | — |
| Dropped | 2989 | lics | Revisiting reachability in timed automata. | 311 | — | — | — |
| Dropped | 1400 | lpnmr | NoHR: Integrating XSB Prolog with the OWL 2 Profiles and Beyond. | 312 | — | — | — |
| Dropped | 1050 | kr | Variable Elimination for DLP-Functions. | 314 | 300 | 310 | — |
| Dropped | 2524 | lics | Identity Testing for Radical Expressions. | 315 | 320 | 328 | — |
| Dropped | 1592 | cav | Minimal Logic Detection and Exporting SMTLIB Problems with Dolmen. | 316 | — | — | — |
| Dropped | 1132 | kr | Extension Enforcement under Grounded Semantics in Abstract Argumentation. | 317 | — | — | — |
| Dropped | 2266 | cav | JayHorn: A Framework for Verifying Java programs. | 318 | — | — | — |
| Dropped | 2292 | cav | Approaching Symbolic Parallelization by Synthesis of Recurrence Decompositions. | 320 | — | — | — |
| Dropped | 2855 | lics | Playing with Repetitions in Data Words Using Energy Games. | 322 | — | — | — |
| Dropped | 2329 | lics | Approximate Evaluation of Quantitative Second Order Queries. | 326 | — | — | — |

### Union of the S23 and S16H top 60

| ID | Venue | Paper | S16H | S21P | S22 | S23 |
| --- | --- | --- | --- | --- | --- | --- |
| 979 | kr | Explainable Planning Using Answer Set Programming. | 2 | 2 | 2 | 1 |
| 1343 | lpnmr | xASP: An Explanation Generation System for Answer Set Programming. | 1 | 1 | 1 | 2 |
| 1700 | cav | Neural Network Robustness as a Verification Property: A Principled Case Study. | 5 | 5 | 5 | 3 |
| 1877 | cav | An Abstraction-Based Framework for Neural Network Verification. | 3 | 3 | 3 | 4 |
| 1393 | lpnmr | Backdoor Trees for Answer Set Programming. | 7 | 10 | 10 | 5 |
| 1626 | cav | The Vehicle Tutorial: Neural Network Verification with Vehicle. | 4 | 4 | 4 | 6 |
| 1648 | cav | NNV 2.0: The Neural Network Verification Tool. | 10 | 8 | 8 | 7 |
| 1920 | cav | Verification of Deep Convolutional Neural Networks Using ImageStars. | 6 | 6 | 7 | 8 |
| 1185 | kr | The Ultimate Guide to Forgetting in Answer Set Programming. | 8 | 7 | 6 | 9 |
| 1305 | lpnmr | Statistical Statements in Probabilistic Logic Programming. | 14 | 9 | 9 | 10 |
| 1083 | kr | Knowledge-Based Transfer Learning Explanation. | 15 | 14 | 11 | 11 |
| 1082 | kr | A General Approach to Reasoning with Probabilities - Extended Abstract. | 42 | 30 | 25 | 12 |
| 1419 | lpnmr | Answer Set Programming with Graded Modality. | 33 | 37 | 31 | 13 |
| 1405 | lpnmr | Answer Set Programs with Queries over Subprograms. | 26 | 32 | 28 | 14 |
| 911 | kr | Answer Set Programming with Composed Predicate Names. | 29 | 21 | 21 | 15 |
| 1337 | lpnmr | Pinpointing Axioms in Ontologies via ASP. | 24 | 16 | 16 | 16 |
| 1921 | cav | NNV: The Neural Network Verification Tool for Deep Neural Networks and Learning-Enabled Cyber-Physical Systems. | 12 | 12 | 14 | 17 |
| 1407 | lpnmr | moviola: Interpreting Dynamic Logic Programs via Multi-shot Answer Set Programming. | 27 | 29 | 29 | 18 |
| 903 | kr | An Evolutionary Algorithm for Rule Learning over Knowledge Graphs. | 32 | 26 | 27 | 19 |
| 1627 | cav | Supporting Standardization of Neural Networks Verification with VNNLIB and CoCoNet. | 13 | 13 | 13 | 20 |
| 1342 | lpnmr | Towards Causality-Based Conflict Resolution in Answer Set Programs. | 23 | 20 | 19 | 21 |
| 1717 | cav | Shared Certificates for Neural Network Verification. | 17 | 15 | 15 | 22 |
| 1143 | kr | Omission-Based Abstraction for Answer Set Programs. | 9 | 11 | 12 | 23 |
| 1395 | lpnmr | The Design of the Seventh Answer Set Programming Competition. | 11 | 18 | 17 | 24 |
| 1733 | cav | Self-correcting Neural Networks for Safe Classification. | 22 | 23 | 23 | 25 |
| 899 | kr | Augmenting Logic-based Knowledge Graphs: The Case of Company Graphs. | 21 | 22 | 22 | 26 |
| 989 | kr | Neuro-Symbolic Probabilistic Argumentation Machines. | 41 | 35 | 34 | 27 |
| 1102 | kr | From Knowledge Graph Embedding to Ontology Embedding? An Analysis of the Compatibility between Vector Space Representations and Rules. | 19 | 19 | 18 | 28 |
| 1302 | lpnmr | Modal Logic S5 in Answer Set Programming with Lazy Creation of Worlds. | 31 | 24 | 24 | 29 |
| 1710 | cav | Neural Networks in Imandra: Matrix Representation as a Verification Choice. | 16 | 17 | 20 | 30 |
| 1006 | kr | Local vs. Global Interpretability of Machine Learning Models in Type 2 Diabetes Mellitus Screening. | 35 | 34 | 32 | 31 |
| 910 | kr | Explainable Acceptance in Probabilistic Abstract Argumentation: Complexity and Approximation. | 37 | 28 | 35 | 32 |
| 1003 | kr | An Explainable Approach of Inferring Potential Medication Effects from Social Media Data. | 44 | 44 | 43 | 33 |
| 1313 | lpnmr | Metric Temporal Answer Set Programming over Timed Traces. | 28 | 25 | 26 | 34 |
| 1835 | cav | Robustness Verification of Semantic Segmentation Neural Networks Using Relaxed Reachability. | 25 | 27 | 33 | 35 |
| 1087 | kr | Argumentation for Explainable Reasoning with Conflicting Medical Recommendations. | 51 | 42 | 44 | 36 |
| 3035 | lics | Unifying Logical and Statistical AI. | 50 | 40 | 40 | 37 |
| 1264 | kr | Generating Conflict-Free Treatments for Patients with Comorbidity Using Answer Set Programming. | 56 | 52 | 48 | 38 |
| 1207 | kr | Negation Without Negation in Probabilistic Logic Programming. | 30 | 33 | 30 | 39 |
| 765 | kr | Faithful Approaches to Rule Learning. | 49 | 47 | 42 | 40 |
| 3079 | lics | Reasoning about Recursive Probabilistic Programs. | 43 | 43 | 45 | 41 |
| 1074 | kr | Towards Lazy Grounding with Lazy Normalization in Answer-Set Programming - Extended Abstract. | 34 | 39 | 38 | 42 |
| 1925 | cav | Systematic Generation of Diverse Benchmarks for DNN Verification. | 52 | 50 | 50 | 43 |
| 959 | kr | Reasoning with Inconsistent Knowledge using the Epistemic Approach to Probabilistic Argumentation. | 46 | 48 | 46 | 44 |
| 2424 | lics | A Nominal Approach to Probabilistic Separation Logic. | 38 | 45 | 47 | 45 |
| 1330 | lpnmr | State Transition in Multi-agent Epistemic Domains Using Answer Set Programming. | 40 | 38 | 39 | 46 |
| 1837 | cav | NNrepair: Constraint-Based Repair of Neural Network Classifiers. | 18 | 31 | 36 | 47 |
| 1678 | cav | QEBVerif: Quantization Error Bound Verification of Neural Networks. | 39 | 41 | 41 | 48 |
| 1296 | lpnmr | ASP-Based Large Neighborhood Prioritized Search for Course Timetabling. | 55 | 57 | 57 | 49 |
| 991 | kr | A Semantic Perspective on Omission Abstraction in ASP. | 47 | 51 | 51 | 50 |
| 767 | kr | ALASPO: An Adaptive Large-Neighbourhood ASP Optimiser. | 54 | 54 | 54 | 51 |
| 1378 | lpnmr | catnap: Generating Test Suites of Constrained Combinatorial Testing with Answer Set Programming. | 48 | 60 | 59 | 52 |
| 751 | kr | Embed2Sym - Scalable Neuro-Symbolic Reasoning via Clustered Embeddings. | 64 | 59 | 58 | 53 |
| 1747 | cav | VPN: Verification of Poisoning in Neural Networks. | 20 | 36 | 37 | 54 |
| 2258 | cav | PSI: Exact Symbolic Inference for Probabilistic Programs. | 36 | 46 | 49 | 55 |
| 1737 | cav | CEG4N: Counter-Example Guided Neural Network Quantization Refinement. | 66 | 62 | 61 | 56 |
| 2206 | cav | Logical Clustering and Learning for Time-Series Data. | 53 | 55 | 56 | 57 |
| 1317 | lpnmr | Epistemic Logic Programs: A Study of Some Properties. | 59 | 49 | 52 | 58 |
| 1282 | lpnmr | Reasoning and Explanation Generation in Ad Hoc Collaboration Between Humans and Embodied AI. | 71 | 74 | 70 | 59 |
| 908 | kr | Reasoning with Contextual Knowledge and Influence Diagrams. | 60 | 58 | 60 | 60 |
| 1803 | cav | Verisig 2.0: Verification of Neural Network Controllers Using Taylor Model Preconditioning. | 57 | 56 | 55 | 61 |
| 1007 | kr | Deep Learning for Haemodialysis Time Series Classification. | 45 | 53 | 53 | 63 |
| 1757 | cav | Learning Probabilistic Termination Proofs. | 58 | 61 | 62 | 67 |
