import json
import logging

from typing import List, Dict, Optional

from sweflow_bench.models import Prediction, SWEFlowInstance, SWEFlowTestInstance

logger = logging.getLogger(__name__)


def load_instances_from_hf(dataset: str, split: str, instance_ids: Optional[List[str]] = None) -> List[SWEFlowInstance]:
    """
    Load instances from HF hub. If instance_ids is provided, only load the instances with the given IDs.
    """
    from datasets import load_dataset as load_dataset

    logger.info(f"Loading dataset {dataset} from HF hub")
    if instance_ids:
        ds = load_dataset(dataset, split=split).filter(lambda x: x["instance_id"] in instance_ids)
    else:
        ds = load_dataset(dataset, split=split)
    return [SWEFlowInstance(**item) for item in ds]


def load_instances(dataset: str, split: str, instance_ids: Optional[List[str]] = None) -> List[SWEFlowInstance]:
    """
    Load instances from HF hub. If instance_ids is provided, only load the instances with the given IDs.
    """
    # TODO: Support other data sources
    instances = load_instances_from_hf(dataset, split, instance_ids)

    return instances


def load_predictions(predictions_path: str) -> Dict[str, Prediction]:
    """
    Load SWE-bench formatted predictions from a .jsonl file.
    """
    if predictions_path.endswith(".jsonl"):
        logger.info(f"Loading predictions from {predictions_path}")
        with open(predictions_path, "r") as f:
            predictions = [Prediction(**json.loads(line)) for line in f]
            return {item.instance_id: item for item in predictions}
    else:
        logger.error(f"Invalid predictions path: {predictions_path}")
        raise ValueError(f"Invalid predictions path: {predictions_path}. Only .jsonl files are supported.")


def load_test_instances(
    dataset: str,
    split: str,
    predictions_path: str,
    instance_ids: List[str] | None = None,
) -> List[SWEFlowTestInstance]:
    """
    Load test instances from the dataset and predictions.
    """

    instances: List[SWEFlowInstance] = load_instances(dataset, split, instance_ids)

    if predictions_path == "gold":
        predictions = "gold"
    else:
        predictions = load_predictions(predictions_path)

    test_instances = []
    for instance in instances:
        prediction = predictions[instance.instance_id] if instance.instance_id in predictions else "gold"
        test_instances.append(instance.to_test_instance(prediction))

    return test_instances
