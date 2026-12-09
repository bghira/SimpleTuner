"""CLI for testing saved dataset access on selected training hosts."""

from .cloud.api import cloud_api_request
from .common import print_json


def cmd_test_datasets(args) -> int:
    result = cloud_api_request(
        "POST",
        "/api/datasets/worker-preflight",
        {"environment": args.environment, "worker_ids": args.worker_ids},
        timeout=45,
    )
    if args.format == "json":
        print_json(result)
    else:
        print(f"Saved environment {result['environment']}")
        for host in result["hosts"]:
            source = "managed snapshot" if host["source"] == "managed" else "worker-local configuration"
            print(f"Rank {host['rank']}  {host['name']}  {host['status']}  ({source})")
            if host["message"]:
                print(f"  {host['message']}")
            for dataset in host["datasets"]:
                print(f"  {dataset['id']} ({dataset['backend']})")
                input_result = dataset["input"]
                print(f"    Input  {input_result['status']}  {input_result['message']}")
                for cache in dataset["caches"]:
                    print(f"    {cache['key']}  {cache['status']}  {cache['message']}")
    return int(any(host["status"] in {"error", "unavailable"} for host in result["hosts"]))
