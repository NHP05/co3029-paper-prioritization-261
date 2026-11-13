"""AST gate banning leaked test IDs, legacy anchor hacks, and hardcoded overrides across src/ and main.py."""

from __future__ import annotations

import ast
import math
import os
from typing import Dict, List, Set, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Banned identifiers / symbol substrings (case-insensitive)
BANNED_SYMBOL_SUBSTRINGS = (
    "solve_test_super_anchor",
    "core_358",
    "pure_12_tail",
    "tier_super",
    "quarantine_pids",
    "known_frontmatter_dois",
    "kr_kryptotag",
    "is_kr_unverified_hardware_crypto",
    "hardware_crypto_keywords",
    "tail_concept_patterns",
    "protected_papers",
    "submission_064171",
    "submission_064833",
    "load_legacy_test_anchor",
    "load_legacy_oof",
)

# Standalone leaked test IDs & hardcoded subset counts (excluding years 2010..2030 and powers of 2 like 1024)
BANNED_STANDALONE_INTS: Set[int] = {
    358, 370,
    1393, 1343, 1185, 979, 1921, 1920, 1877, 1648, 1626, 3049, 2409,
    1372, 896, 756, 885, 743,
    1329, 888, 863, 776, 773, 1299, 1061, 986, 1368, 1320, 1060, 1132,
    2210, 2538, 2460, 2692, 2933, 2326, 2329, 2452, 2573, 2691, 3001,
    1400, 1379, 3059, 2912, 3060, 2828, 2829, 1804, 2476, 1791, 2059,
    874, 997, 952,
    1171, 1228, 954, 1298, 1208, 884, 1248, 1222, 892, 1209,
    1736, 1725, 2863, 1771, 2968, 2211, 820, 873, 1377, 828, 835,
    1013, 1021, 1042, 1157, 1161, 1163, 1164, 1172, 1178, 1179, 1182,
}

# Full leaked ID pool including 1024 and 2022 when appearing in ID containers or id comparisons
LEAKED_ID_POOL: Set[int] = BANNED_STANDALONE_INTS | {1024, 2022}

# Banned clamp / benchmark floor floats
BANNED_FLOATS: Tuple[float, ...] = (
    0.638,
    0.640,
    0.63839,
    0.63987,
    0.64171,
    0.64335,
    0.64522,
    0.64833,
    1.9339,
    1.933902,
)

# Hardcoded title substrings (including the 28-title tail list) & S2/CEUR collision URLs
BANNED_STRING_SUBSTRINGS = (
    "submission_old",
    "submission_064171",
    "submission_064833",
    "9726da1ec6638b6b4f60f17fd9455a2fa55d7095",
    "1d517ee6c466ba2ca5eb51f2f116e456299fd4e9",
    "8e42e29fda871771a1e22ebc95d96aac2bf097f3",
    "ceur-ws.org/vol-3799/abstract2gde24.pdf",
    "krypto-tag",
    "ntruencrypt",
    "amd sev",
    "without beth definability and craig",
    "care robots learning rules of ethical behavior",
    "conditional literals via the sm operator",
    "inference with system w satisfies syntax splitting",
    "diagnosis of active systems with abstract observations",
    "situation calculus action theories",
    "sahlqvist-type correspondence theory",
    "querying inconsistent prioritized data with orbits",
    "intermediate and conditional effects in temporal planning",
    "sequent-type calculus for three-valued default logic",
    "relaxing and restraining queries for obda",
    "projective beth definability and craig interpolation",
    "closed predicates in description logics",
    "polysemy of spatial prepositions",
    "grounded semantics in abstract argumentation",
    "generalized consistent query answering under existential rules",
    "second-order specifications and quantifier elimination",
    "refining and generalizing p-log",
    "yoneda reduction of polymorphic types",
    "datalogmtl with negation under stable models",
    "policies, penalties, and autonomous agents",
    "regular open apis",
    "simulation for supply chains contract execution",
    "measuring inconsistency over sequences of business rule cases",
    "multi-head guarded existential rules over fixed signatures",
    "sequential equilibrium in games of imperfect recall",
    "parallelisable existential rules: a story of pieces",
)


def _collect_docstring_node_ids(tree: ast.AST) -> Set[int]:
    """Identify AST node ids for module, class, and function docstrings."""
    doc_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _iter_target_python_files() -> List[str]:
    """Collect all .py files under src/, scripts/, and main.py."""
    targets: List[str] = []
    main_py = os.path.join(REPO_ROOT, "main.py")
    if os.path.isfile(main_py):
        targets.append(main_py)

    for folder in ("src", "scripts"):
        root_dir = os.path.join(REPO_ROOT, folder)
        if not os.path.isdir(root_dir):
            continue
        for root, _, files in os.walk(root_dir):
            for fname in sorted(files):
                if fname.endswith(".py"):
                    targets.append(os.path.join(root, fname))
    return targets


def _scan_file_ast(file_path: str) -> List[str]:
    """Scan a single Python file AST and return violation descriptions."""
    rel = os.path.relpath(file_path, REPO_ROOT).replace("\\", "/")
    with open(file_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, filename=rel)
    docstring_ids = _collect_docstring_node_ids(tree)
    violations: List[str] = []

    for node in ast.walk(tree):
        # 1. Identifier names in definitions, references, attributes, and arguments
        ident_names: List[str] = []
        if isinstance(node, ast.Name):
            ident_names.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ident_names.append(node.name)
        elif isinstance(node, ast.Attribute):
            ident_names.append(node.attr)
        elif isinstance(node, ast.arg):
            ident_names.append(node.arg)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            ident_names.append(node.arg)

        for name in ident_names:
            low = name.lower()
            for banned in BANNED_SYMBOL_SUBSTRINGS:
                if banned in low:
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)}: banned symbol '{name}' ({banned})")

        # 2. Integer/Float/String constants
        if isinstance(node, ast.Constant):
            val = node.value
            if type(val) is int and val in BANNED_STANDALONE_INTS:
                violations.append(f"{rel}:{node.lineno}: banned hardcoded test-ID/subset int {val}")
            elif type(val) is float:
                for b_flt in BANNED_FLOATS:
                    if math.isclose(val, b_flt, rel_tol=0.0, abs_tol=1e-7):
                        violations.append(f"{rel}:{node.lineno}: banned anchor/clamp float {val}")
            elif isinstance(val, str):
                low = val.lower()
                for sub in BANNED_STRING_SUBSTRINGS:
                    if sub in low:
                        violations.append(f"{rel}:{node.lineno}: banned hardcoded string '{sub}'")
                if id(node) not in docstring_ids:
                    for sub in BANNED_SYMBOL_SUBSTRINGS:
                        if sub in low:
                            violations.append(f"{rel}:{node.lineno}: banned symbol string '{sub}'")

        # 3. Multi-element container literals containing >=2 leaked test IDs (catches 1024/2022 inside ID sets)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            int_elts = [
                elt.value
                for elt in node.elts
                if isinstance(elt, ast.Constant) and type(elt.value) is int
            ]
            leaked_hits = [v for v in int_elts if v in LEAKED_ID_POOL]
            if len(int_elts) >= 3 and len(leaked_hits) >= 2:
                violations.append(
                    f"{rel}:{node.lineno}: container literal holds leaked test IDs {sorted(set(leaked_hits))}"
                )

        # 4. Direct comparisons checking id == <leaked_id> or id in {...}
        if isinstance(node, ast.Compare):
            left_src = ast.unparse(node.left).lower() if hasattr(ast, "unparse") else ""
            if "id" in left_src or "pid" in left_src:
                for comp in node.comparators:
                    if isinstance(comp, ast.Constant) and type(comp.value) is int and comp.value in LEAKED_ID_POOL:
                        violations.append(f"{rel}:{node.lineno}: ID comparison against {comp.value}")

    return violations


def test_zero_hardcoding_across_src_main_and_scripts() -> None:
    """Block any leaked test IDs, legacy anchor hacks, or hardcoded title lists via AST scan."""
    files = _iter_target_python_files()
    assert len(files) > 0, "No Python files found under src/, scripts/, or main.py"

    all_violations: Dict[str, List[str]] = {}
    for fpath in files:
        # Exclude doc_synchronizer only if it stores purely reporting/docs templates? No, doc_synchronizer
        # shouldn't contain hardcoded 0.64171 / core_358 / pure_12_tail either!
        v = _scan_file_ast(fpath)
        if v:
            all_violations[fpath] = v

    if all_violations:
        formatted = "\n".join(item for items in all_violations.values() for item in items)
        raise AssertionError(f"Zero-hardcoding AST audit failed:\n{formatted}")
