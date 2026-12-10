"""CLI entry point for the reduced technical validation."""
import argparse
import logging

from src.config import VALIDATION_SAMPLE_SIZE
from src.pipelines.training_pipeline import run_training_pipeline


def main() -> None:
    """Run the reproducible reduced validation pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=VALIDATION_SAMPLE_SIZE,
        help=f"Stratified sample size (default: {VALIDATION_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Train on the full cleaned dataset (ignores --sample-size).",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Register the model in the MLflow Model Registry (champion/challenger).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    try:
        result = run_training_pipeline(
            sample_size=None if args.full_data else args.sample_size
        )
        if args.register:
            from src.models.registry import register_and_promote

            register_and_promote(
                result["model_uri"], result["run_id"], result["f1_macro"],
                full_training=args.full_data,
            )
    except Exception:
        logging.getLogger(__name__).exception("Validation pipeline failed")
        raise


if __name__ == "__main__":
    main()
