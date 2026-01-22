import json
import logging
import argparse

from typing import List
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from sweflow_bench.utils import load_test_instances
from sweflow_bench.models import SWEFlowTestInstance

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory to save the results.")

    parser.add_argument("--dataset", type=str, required=True, help="Dataset to evaluate.")
    parser.add_argument("--split", type=str, default="train", help="Split to evaluate.")

    parser.add_argument("--prediction-path", type=str, required=True, help="Path to the predictions.")
    parser.add_argument("--instance-ids", type=str, nargs="+", default=None, help="Instance IDs to evaluate.")

    parser.add_argument("--batch-mode", action="store_true", help="Run in batch mode.")
    parser.add_argument("--num-workers", type=int, default=10, help="Number of workers to use for parallel evaluation.")

    args = parser.parse_args()

    return args


def run_single_test_instance(test_instance: SWEFlowTestInstance, output_dir: Path):
    """
    Run a single test instance.
    """

    logger.info(f"Running test instance {test_instance.instance_id}, output directory: {output_dir}")

    result = test_instance.evaluate()
    result_path = output_dir / "report.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)

    # write patch
    with open(output_dir / "patch.diff", "w") as f:
        f.write(test_instance.model_patch)

    # write report
    with open(result_path, "w") as f:
        json.dump(
            {
                test_instance.instance_id: {
                    "resolved": result.resolved,
                    "patch_is_None": result.empty_patch,
                    "patch_exists": not result.empty_patch,
                    "patch_successfully_applied": result.patch_applied,
                },
            },
            f,
            indent=4,
        )

    # write test log
    with open(output_dir / "test_output.txt", "w") as f:
        f.write(result.test_log)


def run_batch_test_instances(
    test_instances: List[SWEFlowTestInstance],
    output_dir: Path,
    num_workers: int,
):
    """
    Run a batch of test instances.
    """
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(
            run_single_test_instance,
            test_instance,
            output_dir / test_instance.instance_id,
        ) for test_instance in test_instances]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Running test instances"):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Error running test instance {future.result().instance_id}: {e}")
                continue


def main():
    args = parse_args()

    test_instances = load_test_instances(
        args.dataset,
        args.split,
        args.prediction_path,
        args.instance_ids,
    )

    if args.batch_mode:
        run_batch_test_instances(test_instances, args.output_dir, args.num_workers)
    else:
        for test_instance in test_instances:
            run_single_test_instance(test_instance, args.output_dir)


if __name__ == "__main__":
    main()
