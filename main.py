"""Central CLI Orchestrator for the CO3029 Paper Prioritization Two-Stage System."""

from __future__ import annotations

import argparse
import sys

from scripts.run_eda import run_eda
from scripts.run_inference import run_inference
from scripts.run_train_cv import run_train_cv
from src.utils.logger import get_logger
from src.utils.system_env import detect_hardware, load_all_configs, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CO3029 Paper Prioritization - Two-Stage Data Mining Orchestrator"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "eda", "cv", "inference"],
        help="Execution mode: 'eda', 'cv', 'inference', or 'all' (default).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_all_configs()
    seed = int(config.get("project", {}).get("seed", 42))
    set_global_seed(seed)

    logger = get_logger("co3029.main")
    hw = detect_hardware()
    logger.info(
        f"System initialized | Device={hw['device']} | CPUs={hw['cpu_logical_cores']} "
        f"(workers={hw['num_workers']}) | RAM={hw['ram_total_gb']}GB | Seed={seed}"
    )

    if args.mode == "eda":
        run_eda()
    elif args.mode == "cv":
        run_train_cv()
    elif args.mode == "inference":
        run_inference()
    elif args.mode == "all":
        run_eda()
        run_inference()

    logger.info("Pipeline execution finished successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
