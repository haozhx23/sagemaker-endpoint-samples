#!/usr/bin/env bash
# Build the image once and push it to every Region in REGIONS (SageMaker pulls images only from
# ECR in the endpoint's own Region). Writes container/.last_images.json: {"<region>": "<uri>"}.
#   REGIONS="us-west-2 us-east-2" ./build_and_push.sh
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
regions="${REGIONS:-${AWS_REGION:-$(aws configure get region)}}"
repository="${ECR_REPOSITORY:-sagemaker-vllm}"
tag="${IMAGE_TAG:-vllm-0.28.0-cu129-$(date -u +%y%m%d%H%M)}"
account_id="$(aws sts get-caller-identity --query Account --output text)"
local_tag="${repository}:${tag}"

# --provenance/--sbom off: SageMaker rejects OCI image indexes, it needs a single manifest.
docker build --pull --platform linux/amd64 --provenance=false --sbom=false \
  -t "${local_tag}" "${script_dir}"

pushed=()
for region in ${regions}; do
  registry="${account_id}.dkr.ecr.${region}.amazonaws.com"
  image_uri="${registry}/${repository}:${tag}"
  aws ecr describe-repositories --repository-names "${repository}" --region "${region}" \
    >/dev/null 2>&1 \
    || aws ecr create-repository --repository-name "${repository}" --region "${region}" >/dev/null
  aws ecr get-login-password --region "${region}" \
    | docker login --username AWS --password-stdin "${registry}" >/dev/null
  docker tag "${local_tag}" "${image_uri}"
  docker push "${image_uri}"
  manifest_type="$(
    aws ecr describe-images --repository-name "${repository}" --image-ids "imageTag=${tag}" \
      --region "${region}" --query 'imageDetails[0].imageManifestMediaType' --output text
  )"
  if [[ "${manifest_type}" != "application/vnd.docker.distribution.manifest.v2+json" ]]; then
    echo "Unsupported ECR manifest in ${region} after push: ${manifest_type}" >&2
    exit 1
  fi
  echo "Pushed: ${image_uri}"
  pushed+=("${region}=${image_uri}")
done

python3 - "${script_dir}/.last_images.json" "${pushed[@]}" <<'PY'
import json, os, sys
path, entries = sys.argv[1], sys.argv[2:]
images = json.load(open(path)) if os.path.exists(path) else {}
images.update(entry.split("=", 1) for entry in entries)
with open(path, "w") as handle:
    handle.write(json.dumps(images, indent=2) + "\n")
print("Images:", json.dumps(images))
PY
