"""Deploy one vLLM endpoint with PREFIX_AWARE routing. Run once per Region.

    deploy.py --region us-west-2 --model-s3-uri s3://<bucket>/<prefix>/ --role-arn <arn>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3

HERE = Path(__file__).resolve().parent
IMAGES_FILE = HERE / "container" / ".last_images.json"


def execution_role(session: boto3.Session, role_arn: str | None) -> str:
    role = role_arn or os.environ.get("SAGEMAKER_EXECUTION_ROLE_ARN")
    if role:
        return role
    caller = session.client("sts").get_caller_identity()["Arn"]
    match = re.match(r"^arn:[^:]+:sts::\d+:assumed-role/([^/]+)/[^/]+$", caller)
    if match:
        return session.client("iam").get_role(RoleName=match.group(1))["Role"]["Arn"]
    raise ValueError("Pass --role-arn or set SAGEMAKER_EXECUTION_ROLE_ARN.")


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def wait_for_endpoint(sm: Any, name: str) -> dict[str, Any]:
    last_status = ""
    while True:
        description = sm.describe_endpoint(EndpointName=name)
        status = description["EndpointStatus"]
        if status != last_status:
            print(f"Endpoint {name}: {status}", flush=True)
            last_status = status
        if status == "InService":
            return description
        if status in {"Failed", "OutOfService"}:
            raise RuntimeError(f"Endpoint reached {status}: {description.get('FailureReason')}")
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--region", required=True)
    parser.add_argument("--image", help="defaults to container/.last_images.json")
    parser.add_argument("--name-prefix", help="defaults to xr-<region>")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--model-s3-uri", help="uncompressed model directory in the same Region")
    parser.add_argument("--served-model-name", default="qwen3.5-2b")
    parser.add_argument("--instance-type", default="ml.g6.xlarge")
    parser.add_argument("--instance-count", type=int, default=2)
    parser.add_argument("--prefix-length", type=int, default=4096, help="bytes, 1024-65536")
    parser.add_argument("--concurrency-threshold", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--language-model-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--provision-timeout", type=int, default=900, help="seconds")
    parser.add_argument("--startup-timeout", type=int, default=1800, help="seconds")
    parser.add_argument("--role-arn", help="SageMaker execution role")
    parser.add_argument("--state", type=Path, help="defaults to .state/<name-prefix>.json")
    parser.add_argument("--dry-run", action="store_true", help="print API requests only")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()

    image = args.image
    if not image:
        if not IMAGES_FILE.is_file():
            parser.error("pass --image or run container/build_and_push.sh first")
        image = json.loads(IMAGES_FILE.read_text("utf-8")).get(args.region)
        if not image:
            parser.error(f"no image for {args.region} in {IMAGES_FILE}")
    image_match = re.match(
        r"^\d+\.dkr\.ecr(?:-fips)?\.([^.]+)\.amazonaws\.com(?:\.cn)?/", image
    )
    if not image_match or image_match.group(1) != args.region:
        parser.error("the image must be an ECR URI in --region")
    if args.instance_count < 1:
        parser.error("--instance-count must be >= 1")
    if not 1024 <= args.prefix_length <= 65536:
        parser.error("--prefix-length must be between 1024 and 65536")
    if not 1 <= args.concurrency_threshold <= 1024:
        parser.error("--concurrency-threshold must be between 1 and 1024")
    if args.model_s3_uri and not args.model_s3_uri.startswith("s3://"):
        parser.error("--model-s3-uri must start with s3://")

    prefix = args.name_prefix or f"xr-{args.region}"
    normalized = re.sub(r"[^A-Za-z0-9-]+", "-", prefix).strip("-")
    if not normalized:
        parser.error("--name-prefix must contain an alphanumeric character")
    base = f"{normalized[:40]}-{datetime.now(UTC).strftime('%y%m%d-%H%M%S')}"
    state_path = args.state or HERE / ".state" / f"{prefix}.json"
    state = {
        "region": args.region,
        "model_name": f"{base}-model",
        "endpoint_config_name": f"{base}-config",
        "endpoint_name": f"{base}-endpoint",
        "status": "starting",
        "created_at": datetime.now(UTC).isoformat(),
    }
    session = boto3.Session(region_name=args.region)
    environment = {
        # container/serve converts SM_VLLM_FOO_BAR to --foo-bar.
        "SM_VLLM_MODEL": "/opt/ml/model" if args.model_s3_uri else args.model,
        "SM_VLLM_SERVED_MODEL_NAME": args.served_model_name,
        "SM_VLLM_MAX_MODEL_LEN": str(args.max_model_len),
        "SM_VLLM_GPU_MEMORY_UTILIZATION": str(args.gpu_memory_utilization),
        "SM_VLLM_ENABLE_PREFIX_CACHING": "",
        "SM_VLLM_ENABLE_PROMPT_TOKENS_DETAILS": "",
    }
    if args.language_model_only:
        environment["SM_VLLM_LANGUAGE_MODEL_ONLY"] = ""
    container: dict[str, Any] = {"Image": image, "Environment": environment}
    if args.model_s3_uri:
        container["ModelDataSource"] = {
            "S3DataSource": {
                "S3Uri": args.model_s3_uri,
                "S3DataType": "S3Prefix",
                "CompressionType": "None",
            }
        }
    tags = [
        {"Key": "sample", "Value": "sagemaker-cross-region-prefix-aware"},
        {"Key": "topic", "Value": prefix},
        {"Key": "engine", "Value": "vllm"},
        {"Key": "engine-version", "Value": "0.28.0"},
        {"Key": "routing", "Value": "prefix_aware"},
    ]
    requests = {
        "create_model": {
            "ModelName": state["model_name"],
            "ExecutionRoleArn": execution_role(session, args.role_arn),
            "PrimaryContainer": container,
            "Tags": tags,
        },
        "create_endpoint_config": {
            "EndpointConfigName": state["endpoint_config_name"],
            "ProductionVariants": [
                {
                    "VariantName": "AllTraffic",
                    "ModelName": state["model_name"],
                    "InstanceType": args.instance_type,
                    "InitialInstanceCount": args.instance_count,
                    "VariantInstanceProvisionTimeoutInSeconds": args.provision_timeout,
                    "ContainerStartupHealthCheckTimeoutInSeconds": args.startup_timeout,
                    "ModelDataDownloadTimeoutInSeconds": 1800,
                    "RoutingConfig": {
                        "RoutingStrategy": "PREFIX_AWARE",
                        "PrefixAwareRoutingConfig": {
                            "PrefixLength": args.prefix_length,
                            "ConcurrencyThreshold": args.concurrency_threshold,
                        },
                    },
                }
            ],
            "Tags": tags,
        },
        "create_endpoint": {
            "EndpointName": state["endpoint_name"],
            "EndpointConfigName": state["endpoint_config_name"],
            "Tags": tags,
        },
    }
    if args.dry_run:
        print(json.dumps({"region": args.region, "requests": requests}, indent=2))
        return

    sm = session.client("sagemaker")
    save_state(state_path, state)
    try:
        for operation, params in requests.items():
            print(f"{operation}: {next(iter(params.values()))}", flush=True)
            getattr(sm, operation)(**params)
            state["status"] = operation
            save_state(state_path, state)
        if not args.no_wait:
            description = wait_for_endpoint(sm, state["endpoint_name"])
            state["status"] = "InService"
            state["endpoint_arn"] = description["EndpointArn"]
            save_state(state_path, state)
    except Exception:
        state["status"] = "failed"
        save_state(state_path, state)
        print(f"Deployment failed. Resource names are recorded in {state_path}.", flush=True)
        raise
    print(f"State: {state_path}")
    print(f"Endpoint: {state['endpoint_name']}")


if __name__ == "__main__":
    main()
