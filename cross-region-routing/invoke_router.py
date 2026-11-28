"""Invoke an inference router (sagemaker-inference-router-runtime InvokeInferenceRouter).

The body is the same as for InvokeEndpoint (vLLM /invocations, OpenAI chat format). Each response
tells which destination served the request and why (local-preferred / capacity-available /
failover / only-healthy). With --repeat, the same request is sent several times; with a long
--system-file, cached_tokens shows whether the repeats hit the vLLM prefix cache of one instance.

    invoke_router.py --region us-west-2 --router xr-qwen --target qwen3-5-2b
    invoke_router.py --region us-west-2 --router xr-qwen --target qwen3-5-2b \
        --system-file shared_prompt.txt --repeat 5 --prefix-aware-id tenant-a
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import boto3
from botocore.config import Config


def short_arn(arn: str | None) -> str | None:
    # arn:aws:sagemaker:us-east-2:111122223333:endpoint/name -> us-east-2:endpoint/name
    if not arn:
        return arn
    parts = arn.split(":", 5)
    return f"{parts[3]}:{parts[5]}" if len(parts) == 6 else arn


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--region", required=True, help="the router's Region")
    parser.add_argument("--router", required=True, help="inference router name")
    parser.add_argument("--target", required=True, help="routing target name")
    parser.add_argument("--model", default="qwen3.5-2b", help="the served model name")
    parser.add_argument("--prompt", default="Say hello in one short sentence.")
    parser.add_argument("--system-file", type=Path, help="system prompt, e.g. a shared long prefix")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prefix-aware-id", help="forwarded to the destination endpoint")
    parser.add_argument("--repeat", type=int, default=1, help="send the same request N times")
    args = parser.parse_args()

    # The model has up to 60 s per attempt and the router may retry once on another
    # destination, so read_timeout >= 170 s and at most 2 SDK attempts.
    runtime = boto3.client(
        "sagemaker-inference-router-runtime",
        region_name=args.region,
        config=Config(read_timeout=170, retries={"total_max_attempts": 2, "mode": "standard"}),
    )
    # PREFIX_AWARE looks at the first PrefixLength bytes of the body, so the shared part
    # (model, then the system prompt) comes first and per-request fields come after it.
    messages = [{"role": "user", "content": args.prompt}]
    if args.system_file:
        messages.insert(0, {"role": "system", "content": args.system_file.read_text("utf-8")})
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    extra = {"PrefixAwareId": args.prefix_aware_id} if args.prefix_aware_id else {}

    for attempt in range(1, args.repeat + 1):
        started = time.perf_counter()
        response = runtime.invoke_inference_router(
            InferenceRouterName=args.router,
            RoutingTargetName=args.target,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(body).encode(),
            **extra,
        )
        payload = json.loads(response["Body"].read())
        latency_ms = round((time.perf_counter() - started) * 1000)
        if attempt == 1:
            print(payload["choices"][0]["message"]["content"])
        usage = payload.get("usage") or {}
        print(
            json.dumps(
                {
                    "request": attempt,
                    "routed_to": short_arn(response.get("InvokedRoutedResourceArn")),
                    "routing_reason": response.get("RoutingReason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    ),
                    "latency_ms": latency_ms,
                }
            )
        )


if __name__ == "__main__":
    main()
