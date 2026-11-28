# SageMaker 跨 Region 路由与前缀亲和（vLLM / Qwen3.5-2B）

本示例在 `us-west-2` 和 `us-east-2` 各部署一个运行 `Qwen/Qwen3.5-2B` 的 endpoint，再在 `us-west-2` 创建 [inference router](https://docs.aws.amazon.com/sagemaker/latest/dg/inference-router.html)。应用通过 router 调用模型；router 优先使用本地 endpoint，并根据 destination 的错误、节流和超时情况逐步调整跨 Region 流量。

每个 endpoint 默认使用两台 `ml.g6.xlarge`，启用 `PREFIX_AWARE` 路由和 vLLM prefix caching。router 选择 Region，endpoint 按请求前缀选择实例，vLLM 在实例内复用 KV cache。两个 Region 的缓存互不共享。

```mermaid
flowchart LR
  C[应用] -->|InvokeInferenceRouter| R[inference router<br/>us-west-2]
  R -->|本地优先| A[endpoint us-west-2<br/>2 × ml.g6.xlarge<br/>PREFIX_AWARE]
  R -.->|跨 Region 路由| B[endpoint us-east-2<br/>2 × ml.g6.xlarge<br/>PREFIX_AWARE]
```

## 准备

需要 Python 3.12+、Docker、AWS CLI v2、相应 AWS 权限，以及每个 Region 至少两台所选机型的 endpoint 配额。SageMaker 执行角色需能读取镜像和模型文件、写入 CloudWatch Logs；两个模型 bucket 需已存在于各自 Region。

在本目录执行以下命令，替换角色 ARN 和 bucket 名：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub

export SAGEMAKER_EXECUTION_ROLE_ARN='arn:aws:iam::<account>:role/<sagemaker-execution-role>'
BUCKET_USW2='<bucket-in-us-west-2>'
BUCKET_USE2='<bucket-in-us-east-2>'
```

## 部署与调用

### 1. 构建并推送镜像

```bash
REGIONS="us-west-2 us-east-2" bash container/build_and_push.sh
```

`deploy.py` 自动读取生成的 `container/.last_images.json`，无需手工传入镜像 URI。

### 2. 准备模型

两个 Region 使用同一模型 revision：

```bash
hf download Qwen/Qwen3.5-2B \
  --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --local-dir ./Qwen3.5-2B

aws s3 sync ./Qwen3.5-2B "s3://$BUCKET_USW2/models/Qwen3.5-2B/" \
  --exclude '.cache/*' --region us-west-2
aws s3 sync ./Qwen3.5-2B "s3://$BUCKET_USE2/models/Qwen3.5-2B/" \
  --exclude '.cache/*' --region us-east-2
```

### 3. 部署两个 endpoint

```bash
python deploy.py --region us-west-2 \
  --model-s3-uri "s3://$BUCKET_USW2/models/Qwen3.5-2B/"
python deploy.py --region us-east-2 \
  --model-s3-uri "s3://$BUCKET_USE2/models/Qwen3.5-2B/"
```

脚本等待 endpoint 进入 `InService`，并把资源名称与 ARN 写入 `.state/xr-<region>.json`。添加 `--dry-run` 可预览 API 请求；更换机型用 `--instance-type`，其他参数见 `python deploy.py --help`。本例默认只加载模型的文本部分。

### 4. 创建 router

```bash
python router.py create --region us-west-2 --name xr-qwen --target qwen3-5-2b \
  --destination .state/xr-us-west-2.json \
  --destination .state/xr-us-east-2.json
```

`--destination` 也接受已有 endpoint 的 ARN。router 所在 Region 是本地 Region；本地 destination 放在列表首位，列表顺序不改变本地优先策略。

### 5. 调用并观察缓存

```bash
python invoke_router.py --region us-west-2 --router xr-qwen --target qwen3-5-2b
```

使用较长的共享 system prompt 重复调用，观察 `cached_tokens`：

```bash
python -c "print('Refund requests must be filed within 30 days of delivery and include the order number. ' * 200)" > shared_prompt.txt

python invoke_router.py --region us-west-2 --router xr-qwen --target qwen3-5-2b \
  --system-file shared_prompt.txt --repeat 5 --prefix-aware-id tenant-a
```

脚本先打印生成的文本，再为每次请求输出一行 JSON：`routed_to` 是处理请求的 endpoint，`routing_reason` 是路由原因，`prompt_tokens` / `cached_tokens` 是输入与缓存命中的 token 数，`latency_ms` 是客户端测得的耗时。应用调用代码见 `invoke_router.py`。

## 前缀亲和与跨 Region 切换

- **共享内容放在请求 body 前面。** endpoint 使用前 `PrefixLength` 字节判断前缀，默认 4096 字节。示例按 `model`、system prompt、用户问题的顺序构造 body；共享部分不足 4096 字节时，后续变化的内容也会参与路由判断。
- **同一租户保持 `PrefixAwareId` 稳定。** router 将它传给 destination；每次请求生成新 ID 会打散亲和。前缀组较少时负载可能不均匀，选中实例的并发请求数达到 `ConcurrencyThreshold`（默认 32）后，新请求才溢出到其他实例。
- **亲和不保证每次都命中缓存。** 首次请求、实例切换和缓存淘汰都可能降低命中数；转到另一个 Region 后，需要在那边建立缓存。
- **切换与恢复是渐进的。** 本地 destination 出错后，部分请求仍可能失败；容器返回的 5xx 不会由 router 重试到另一 destination。备用 endpoint 需预先运行并具备足够容量。
- **本例使用非流式调用。** router 不支持 response streaming、`SessionId`、`InferenceComponentName` 或 `TargetVariant`。客户端已配置 `read_timeout=170` 和最多两次 SDK 尝试。

## 查看与更新

```bash
python router.py describe --region us-west-2 --name xr-qwen

# 重新部署 endpoint 后，替换 routing target 的 destination 列表
python router.py update --region us-west-2 --name xr-qwen --target qwen3-5-2b \
  --destination .state/xr-us-west-2.json \
  --destination .state/xr-us-east-2.json
```

`update` 整体替换 router 的 routing targets。`describe` 中的 `RoutingStatus` 表示 destination 是否可接收请求；错误、过载和时延情况需结合指标判断。

调用方需要 router 上的 `sagemaker:InvokeInferenceRouter` 和 destination 上的 `sagemaker:InvokeEndpoint`；查询 destination 的 `RoutingStatus` 还需 `sagemaker:DescribeEndpoint`。创建、查看和更新 router 分别需要相应管理权限。跨账号配置见 [cross-account routing](https://docs.aws.amazon.com/sagemaker/latest/dg/inference-router-cross-account.html)。

router 指标写入其所在 Region 的 CloudWatch，使用 PromQL 查询。按 destination 查看最近一小时请求数的示例：

```promql
sum by ("aws.sagemaker.inference_router.destination.arn", "error.type") (
  sum_over_time({"aws.sagemaker.inference_router.invocations",
                 "aws.sagemaker.inference_router.name"="xr-qwen"}[1h]))
```

## 文件与版本

| 文件 | 用途 |
| --- | --- |
| `container/` | 镜像构建、推送与 vLLM 启动脚本 |
| `deploy.py` | 创建 model、endpoint config 和 endpoint，等待部署完成并记录状态 |
| `router.py` | 创建、查看和更新 inference router |
| `invoke_router.py` | 调用 router，输出路由结果与缓存命中数 |

镜像固定为 `vllm/vllm-openai:v0.28.0-cu129` 的 digest；模型 revision 见模型准备命令；boto3 / botocore 固定为 `1.44.11`。
