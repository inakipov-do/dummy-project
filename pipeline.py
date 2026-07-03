import argparse

import yaml
from clearml import Task
from clearml.automation import PipelineController


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def average_test_scores(**train_task_ids):
    """Fetches the reported test_accuracy from each training task and averages it."""
    from clearml import Task

    scores = []
    for step_name, task_id in sorted(train_task_ids.items()):
        trained_task = Task.get_task(task_id=task_id)
        score = trained_task.get_reported_single_value("test_accuracy")
        scores.append(score)

    average_test_accuracy = sum(scores) / len(scores)

    print(f"Per-seed test accuracy: {scores}")
    print(f"Average test accuracy over {len(scores)} seeds: {average_test_accuracy:.4f}")

    logger = Task.current_task().get_logger()
    logger.report_single_value("average_test_accuracy", average_test_accuracy)
    for i, score in enumerate(scores):
        logger.report_single_value(f"test_accuracy_run_{i}", score)

    return average_test_accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--local", action="store_true", help="Run all pipeline steps locally instead of enqueuing them")
    args = parser.parse_args()

    cfg = load_config(args.config)
    project_name = cfg["clearml"]["project_name"]
    seeds = cfg["pipeline"]["seeds"]
    queue = cfg["pipeline"]["queue"]

    pipe = PipelineController(
        name=cfg["clearml"]["pipeline_name"],
        project=project_name,
        version="1.0",
    )
    pipe.set_default_execution_queue(queue)

    pipe.add_step(
        name="generate_data",
        base_task_project=project_name,
        base_task_name=cfg["clearml"]["generate_task_name"],
        cache_executed_step=True,
    )

    train_step_names = []
    for seed in seeds:
        step_name = f"train_seed_{seed}"
        train_step_names.append(step_name)
        pipe.add_step(
            name=step_name,
            parents=["generate_data"],
            base_task_project=project_name,
            base_task_name=cfg["clearml"]["train_task_name"],
            parameter_override={
                "data/random_seed": seed,
                "Args/data-task-id": "${generate_data.id}",
            },
        )
    print({name: f"${{{name}.id}}" for name in train_step_names})

    pipe.add_function_step(
        name="average_scores",
        parents=train_step_names,
        function=average_test_scores,
        function_kwargs={name: f"${{{name}.id}}" for name in train_step_names},
        function_return=["average_test_accuracy"],
    )

    if args.local:
        pipe.start_locally(run_pipeline_steps_locally=True)
    else:
        pipe.start(queue=queue)


if __name__ == "__main__":
    main()
