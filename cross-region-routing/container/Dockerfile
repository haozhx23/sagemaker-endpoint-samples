# vLLM 0.28.0 (CUDA 12.9), pinned by digest. cu129 runs on the default SageMaker ml.g6/g6e driver
# through CUDA forward compatibility (VLLM_ENABLE_CUDA_COMPATIBILITY=1).
ARG BASE_IMAGE=vllm/vllm-openai:v0.28.0-cu129@sha256:ac259a0111c6cf462a72e449962b84f7a624b5cbec24bd7d9ec3b67d40ffd1bf
FROM ${BASE_IMAGE}

COPY serve /usr/local/bin/sagemaker-serve
RUN chmod 755 /usr/local/bin/sagemaker-serve \
    && command -v standard-supervisor \
    && python3 -c "import model_hosting_container_standards"

ENV VLLM_ENABLE_CUDA_COMPATIBILITY=1

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/sagemaker-serve"]
