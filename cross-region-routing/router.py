"""Create, update and describe a SageMaker inference router.

--region is the router's Region, which is also its "local" Region: the router prefers
destinations in it. A destination is a state file written by deploy.py, or an endpoint ARN (for
example an endpoint in another account). Put the local endpoint first; the order only decides
which destination is retried and which is tried when none is Routable.

    router.py create --region us-west-2 --name xr-qwen --target qwen3-5-2b \
        --destination .state/xr-us-west-2.json --destination .state/xr-us-east-2.json
    router.py describe --region us-west-2 --name xr-qwen
    router.py update --region us-west-2 --name xr-qwen --target qwen3-5-2b --destination ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import boto3


def resolve_destination(value: str) -> str:
    if value.startswith("arn:"):
        return value
    path = Path(value)
    if not path.is_file():
        raise SystemExit(f"destination {value!r}: expected a deploy.py state file or an ARN")
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("endpoint_arn"):
        return state["endpoint_arn"]
    sm = boto3.client("sagemaker", region_name=state["region"])
    return sm.describe_endpoint(EndpointName=state["endpoint_name"])["EndpointArn"]


def routing_targets(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {
            "Name": args.target,
            "Destinations": [{"ResourceArn": resolve_destination(d)} for d in args.destination],
        }
    ]


def wait_in_service(sm: Any, name: str, timeout: int = 900) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        description = sm.describe_inference_router(InferenceRouterName=name)
        status = description["Status"]
        if status == "InService":
            return description
        if status == "Failed":
            raise RuntimeError(f"router failed: {description.get('StatusReason')}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"router {name} still {status} after {timeout}s")
        time.sleep(10)


def show(description: dict[str, Any]) -> None:
    description.pop("ResponseMetadata", None)
    print(json.dumps(description, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("create", "update", "describe"):
        p = sub.add_parser(command)
        p.add_argument("--region", required=True, help="the router's (local) Region")
        p.add_argument("--name", required=True, help="inference router name")
        if command in ("create", "update"):
            p.add_argument("--target", required=True, help="routing target name")
            p.add_argument(
                "--destination",
                action="append",
                required=True,
                help="deploy.py state file or endpoint ARN; repeat, local Region first",
            )
        if command == "create":
            p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sm = boto3.client("sagemaker", region_name=args.region)

    if args.command == "create":
        request = {"InferenceRouterName": args.name, "RoutingTargets": routing_targets(args)}
        if args.dry_run:
            print(json.dumps({"region": args.region, "request": request}, indent=2))
            return
        sm.create_inference_router(**request)
        show(wait_in_service(sm, args.name))
    elif args.command == "update":
        # UpdateInferenceRouter replaces all routing targets of the router.
        sm.update_inference_router(
            InferenceRouterName=args.name, RoutingTargets=routing_targets(args)
        )
        show(wait_in_service(sm, args.name))
    elif args.command == "describe":
        show(sm.describe_inference_router(InferenceRouterName=args.name))


if __name__ == "__main__":
    main()
