# vLLM + Qwen3.5-122B-A10B-FP8 on NVIDIA DGX Spark

> **이 리포지토리는 [spark_vllm_docker](https://github.com/JungkwanBan/spark_vllm_docker)로 통합되었습니다.**
> 향후 업데이트는 통합 리포지토리에서 진행됩니다.

[English](README.md)

두 대의 NVIDIA DGX Spark 노드에서 **Qwen/Qwen3.5-122B-A10B-FP8** 모델을 200Gbps RoCE 인터커넥트 기반 Ray 텐서 병렬화로 서빙합니다.

## 아키텍처

```
┌─────────────────────┐  200Gbps RoCE  ┌─────────────────────┐
│   spark01 (head)    │◄──────────────►│   spark02 (worker)  │
│   GB10 GPU (SM121)  │   10.10.10.x   │   GB10 GPU (SM121)  │
│   Ray head + vLLM   │                │   Ray worker         │
│   :8000 (API)       │                │                      │
└─────────────────────┘                └─────────────────────┘
```

- **모델**: Qwen3.5-122B-A10B-FP8 (MoE, FP8 양자화)
- **텐서 병렬화**: TP=2, 두 DGX Spark 노드 간 Ray 분산
- **인터커넥트**: 200Gbps RoCE (RDMA over Converged Ethernet)
- **베이스 이미지**: `nvcr.io/nvidia/pytorch:26.01-py3`
- **GPU 아키텍처**: SM121 (NVIDIA Blackwell GB10)

## 사전 요구사항

- NVIDIA DGX Spark 2대 (또는 GB10/Blackwell aarch64 시스템)
- NVIDIA Container Toolkit 설치
- 노드 간 200Gbps RoCE 또는 InfiniBand 연결
- Docker (BuildKit 활성화)
- 모델 가중치 (양쪽 노드에 다운로드)

### 모델 가중치 다운로드

```bash
# huggingface-cli 사용 (설치: pip install huggingface-hub)
huggingface-cli download Qwen/Qwen3.5-122B-A10B-FP8 \
  --local-dir /path/to/Qwen_Qwen3.5-122B-A10B-FP8
```

## 빌드

### 빠른 빌드 (양쪽 노드에서)

```bash
git clone https://github.com/<your-username>/vllm-qwen3.5-dgx-spark.git
cd vllm-qwen3.5-dgx-spark

# 이미지 빌드 (멀티스테이지: FlashInfer SM121 컴파일 + vLLM nightly 설치)
docker buildx build -t vllm-spark:qwen3.5-fp8 --load .
```

> **참고**: 첫 빌드 시 FlashInfer 컴파일에 상당한 시간이 소요됩니다. 이후 빌드는 Docker BuildKit 캐시를 활용합니다.

### 한 노드에서 빌드 후 전송

```bash
# spark01에서 빌드
docker buildx build -t vllm-spark:qwen3.5-fp8 --load .

# spark02로 전송
docker save vllm-spark:qwen3.5-fp8 | ssh spark02 docker load
```

### 빌드 인자 커스터마이징

| 인자 | 기본값 | 설명 |
|------|--------|------|
| `BUILD_JOBS` | `16` | 병렬 빌드 작업 수 |
| `FLASHINFER_REF` | `main` | FlashInfer git ref (브랜치/태그/SHA) |
| `FLASHINFER_REPO` | `https://github.com/flashinfer-ai/flashinfer.git` | FlashInfer 저장소 |
| `CUTLASS_REF` | `main` | CUTLASS git ref |
| `CUTLASS_REPO` | `https://github.com/NVIDIA/cutlass.git` | CUTLASS 저장소 |
| `VLLM_VERSION` | `vllm==0.16.1rc1.dev75+ge3691988d.cu130` | vLLM wheel 지정자 |
| `TRANSFORMERS_VER` | `5.2.0` | transformers 버전 |
| `TORCH_CUDA_ARCH_LIST` | `12.1a` | 대상 CUDA 아키텍처 |

```bash
# 예시: 특정 FlashInfer 커밋으로 고정
docker buildx build \
  --build-arg FLASHINFER_REF=v0.2.3 \
  --build-arg BUILD_JOBS=8 \
  -t vllm-spark:qwen3.5-fp8 --load .
```

## 배포

### 1. 환경 설정

```bash
cp .env.example .env
# .env 파일을 실제 경로, IP, 인터페이스 이름으로 수정
```

`.env` 주요 설정:

```bash
# 모델 가중치 경로 (양쪽 노드에 존재해야 함)
MODEL_PATH=/path/to/Qwen_Qwen3.5-122B-A10B-FP8

# RoCE 인터페이스 IP (확인: ip addr show)
HEAD_ROCE_IP=10.10.10.1
WORKER_ROCE_IP=10.10.10.2

# 네트워크 인터페이스 이름 (확인: ip link show / ibstat)
ROCE_IF_NAME=enp1s0f0np0
IB_HCA_NAME=rocep1s0f0
```

### 2. 네트워크 인터페이스 확인

```bash
# RoCE / Ethernet 인터페이스 이름 확인
ip link show | grep "state UP"

# InfiniBand HCA 이름 확인
ls /sys/class/infiniband/
# 또는: ibstat
```

### 3. 클러스터 시작

`.env`와 `docker-compose.yml`을 양쪽 노드에 복사 후:

```bash
# spark02 (worker) - 먼저 시작하거나 순서 무관
docker compose --profile worker up -d

# spark01 (head) - worker가 조인할 때까지 자동 대기 후 서빙 시작
docker compose --profile head up -d
```

Head 노드는 worker가 Ray 클러스터에 조인할 때까지 자동으로 대기한 후 vLLM 서버를 시작합니다.

### 4. 동작 확인

```bash
# 로그 확인
docker logs -f vllm-qwen3.5-122b-fp8-head

# API 테스트 (spark01에 접근 가능한 머신에서)
curl http://spark01:8000/v1/models

curl http://spark01:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-122B-A10B-FP8",
    "messages": [{"role": "user", "content": "안녕하세요!"}],
    "max_tokens": 256
  }'
```

### 5. 중지

```bash
# 각 노드에서
docker compose --profile head down    # spark01
docker compose --profile worker down  # spark02
```

## 서빙 파라미터

`.env`에서 설정:

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `HOST_PORT` | `8000` | API 수신 포트 |
| `MAX_MODEL_LEN` | `65536` | 최대 시퀀스 길이 |
| `MAX_NUM_SEQS` | `4` | 최대 동시 시퀀스 수 |
| `GPU_MEMORY_UTILIZATION` | `0.90` | KV 캐시용 GPU 메모리 비율 |
| `SWAP_SPACE` | `0` | CPU 스왑 공간 (GB) |
| `MAX_NUM_BATCHED_TOKENS` | `32768` | 배치당 최대 토큰 수 |

## 적용된 패치

다음 알려진 이슈를 수정하는 패치가 포함되어 있습니다:

1. **fastsafetensors 자연 정렬** - 멀티 노드 `fastsafetensors` 로딩 시 가중치 파일 순서 오류 수정 ([vllm#34180](https://github.com/vllm-project/vllm/issues/34180))
2. **Qwen3.5 MoE RoPE 검증 수정** - transformers 5.x의 `|` 연산자 호환을 위해 `ignore_keys_at_rope_validation`을 `list`에서 `set`으로 변환
3. **FlashInfer cubin 캐시** - 이미 캐시되고 검증된 cubin의 재다운로드 건너뛰기

이 패치들은 업스트림 프로젝트에 수정이 반영되면 불필요해질 수 있습니다.

## 문제 해결

### Worker가 Ray 클러스터에 조인하지 않음
- RoCE 연결 확인: worker 노드에서 `ping -c 3 <HEAD_ROCE_IP>`
- `ROCE_IF_NAME`과 `IB_HCA_NAME`이 실제 인터페이스 이름과 일치하는지 확인
- Worker 로그 확인: `docker logs vllm-qwen3.5-122b-fp8-worker`

### 모델 로딩 중 메모리 부족
- `GPU_MEMORY_UTILIZATION` 감소 (예: `0.85`)
- `MAX_MODEL_LEN` 또는 `MAX_NUM_SEQS` 감소

### FlashInfer 빌드 실패
- 빌드 중 충분한 RAM 확보 (32GB 이상 권장)
- `BUILD_JOBS` 감소 시도 (예: `--build-arg BUILD_JOBS=8`)

## 감사의 말

- [vLLM](https://github.com/vllm-project/vllm) - 고성능 LLM 서빙 엔진
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) - LLM 서빙용 커널 라이브러리
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) - CUDA 선형대수 템플릿
- [spark-vllm-docker](https://github.com/christopherowen/spark-vllm-mxfp4-docker) - Christopher Owen의 DGX Spark vLLM Docker 원본
- [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8) - Alibaba Qwen팀

## 라이선스

MIT
