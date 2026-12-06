"""
Worker command for SimpleTuner CLI.

Connects to an orchestrator panel and executes training jobs.
"""

import argparse


def add_workers_parser(subparsers):
    parser = subparsers.add_parser("workers", help="Inspect and operate orchestrator GPU workers")
    actions = parser.add_subparsers(dest="worker_action", required=True)
    inventory = actions.add_parser("list", help="List workers available to the signed-in user")
    inventory.add_argument("--include-offline", action="store_true")
    inventory.add_argument("--json", action="store_true")
    check = actions.add_parser("test-group", help="Run an NCCL connectivity check in machine-rank order")
    check.add_argument("worker_ids", metavar="WORKER_ID", nargs="+")
    check.add_argument("--port", type=int, default=29500)
    check.add_argument("--allow-mixed-gpu-models", action="store_true")
    preflight = actions.add_parser("test-datasets", help="Check a saved environment's datasets from each selected worker")
    preflight.add_argument("environment", metavar="ENV")
    preflight.add_argument("worker_ids", metavar="WORKER_ID", nargs="+")
    preflight.add_argument("--format", choices=("table", "json"), default="table")
    configure = actions.add_parser("configure", help="Configure worker rendezvous and training devices")
    configure.add_argument("worker_id")
    configure.add_argument("--address", help="Reachable host or IP. Pass an empty string to use the agent address.")
    configure.add_argument(
        "--gpu-ids", nargs="*", type=int, help="Ordered CUDA device IDs. Omit values to restore agent defaults."
    )
    revision = actions.add_parser("revision", help="Show the connected process revision and update state")
    revision.add_argument("worker_id")
    update = actions.add_parser("update", help="Drain an idle opted-in worker and update its source")
    update.add_argument("worker_id")
    update.add_argument("--branch", required=True)
    update.add_argument("--expected-revision", required=True)
    for action in ("drain", "resume"):
        command = actions.add_parser(action, help=f"{action.title()} worker scheduling")
        command.add_argument("worker_id")
    parser.set_defaults(func=cmd_workers)


def cmd_workers(args) -> int:
    import time
    from urllib.parse import quote

    from .cloud.api import cloud_api_request
    from .common import print_json

    if args.worker_action == "test-datasets":
        from .worker_preflight import cmd_test_datasets

        return cmd_test_datasets(args)
    if args.worker_action == "list":
        query = "?include_offline=true" if args.include_offline else ""
        workers = cloud_api_request("GET", "/api/training/launch-workers" + query)
        if args.json:
            print_json(workers)
        else:
            print("ID\tNAME\tSTATUS\tGPU")
            for worker in workers:
                print(f"{worker['id']}\t{worker['name']}\t{worker['status']}\t{worker['gpu'] or '-'}")
        return 0
    if args.worker_action == "test-group":
        check = cloud_api_request(
            "POST",
            "/api/training/worker-group-checks",
            data={
                "worker_ids": args.worker_ids,
                "port": args.port,
                "allow_mixed_gpu_models": args.allow_mixed_gpu_models,
            },
        )
        job_id = check["job_id"]
        print(f"NCCL check {job_id}", flush=True)
        while True:
            result = cloud_api_request("GET", f"/api/training/worker-group-checks/{quote(job_id, safe='')}")
            if result["terminal"]:
                for host in result["hosts"]:
                    print(f"Rank {host['rank']} · {host['name']} · {host['status']}")
                if result.get("error"):
                    print(result["error"])
                return 0 if result["status"] == "completed" else 1
            time.sleep(1)
    worker_path = f"/api/admin/workers/{quote(args.worker_id, safe='')}"
    if args.worker_action == "revision":
        print_json(cloud_api_request("GET", f"{worker_path}/revision"))
        return 0
    if args.worker_action == "update":
        print_json(
            cloud_api_request(
                "POST", f"{worker_path}/update", data={"branch": args.branch, "expected_revision": args.expected_revision}
            )
        )
        return 0
    if args.worker_action == "configure":
        changes = {}
        if args.address is not None:
            changes["distributed_address_override"] = args.address or None
        if args.gpu_ids is not None:
            changes["gpu_ids"] = args.gpu_ids or None
        if not changes:
            print("Supply --address or --gpu-ids.")
            return 1
        print_json(cloud_api_request("PATCH", worker_path, data=changes))
        return 0
    result = cloud_api_request("POST", f"{worker_path}/{args.worker_action}")
    print(f"{result['worker_id']} · {result['status']}")
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    """Handle worker command - connect to orchestrator as a worker agent."""
    orchestrator_url = getattr(args, "orchestrator_url", None)
    worker_token = getattr(args, "worker_token", None)
    name = getattr(args, "name", None)
    persistent = getattr(args, "persistent", False)
    verbose = getattr(args, "verbose", False)

    # Build namespace for worker agent
    import asyncio
    import logging

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        from simpletuner.worker_agent import WorkerAgent, WorkerConfig

        # Get config from args or environment
        if orchestrator_url and worker_token:
            config = WorkerConfig(
                orchestrator_url=orchestrator_url.rstrip("/"),
                worker_token=worker_token,
                name=name or __import__("socket").gethostname(),
                persistent=persistent,
            )
        else:
            config = WorkerConfig.from_env()

        agent = WorkerAgent(config)
        asyncio.run(agent.run())
        return 0
    except ValueError as e:
        print(f"Configuration error: {e}")
        return 1
    except KeyboardInterrupt:
        print("\nWorker stopped by user.")
        return 130
    except Exception as e:
        print(f"Error running worker: {e}")
        import traceback

        traceback.print_exc()
        return 1
