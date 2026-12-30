# GPT-SoVITS-ko

한국어 특화 음성 복제 TTS 서비스. [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) (MIT) 를 기반으로 WebUI 를 제거하고 **CLI 파이프라인 + REST API** 구조로 재설계했습니다.

> 소량의 음성 데이터 (1~5분) 로 화자 목소리를 학습하고, REST API 로 실시간 합성.

---

## 핵심 기능

- **단일 명령 E2E 파이프라인**: raw audio → 전처리 → 학습 → voice.yaml 생성까지 한 번에
- **자동 모델 다운로드**: pretrained weight / Whisper / Voice Isolator 등 첫 호출 시 자동 수급 — 사전 준비 불필요
- **학습 / 추론 이미지 분리**: Docker `--target infer` (가벼움) vs `--target train` (학습 의존성 포함)
- **REST API + 검수 UI**: FastAPI 기반 합성 + 학습 중간 산출물 (ASR 라벨) 검수
- **학습 산출물 자동 정리**: `cleanup-voice` 명령으로 voice.yaml 의 weight/ref_audio 만 남기고 회수

---

## 디렉토리

```
GPT-SoVITS-ko/
├── main.py                 # CLI 엔트리포인트
├── config.yaml             # 서비스 설정
├── src/
│   ├── server/             # FastAPI 라우터
│   ├── cli/                # serve / pipeline / cleanup 등 명령 dispatcher
│   └── config/             # config / voice profile dataclass
├── scripts/
│   ├── data_preparation/   # isolate, slice, asr
│   ├── preprocessing/      # text, hubert, sv, semantic, bert
│   ├── training/           # s1 (GPT) / s2 (SoVITS)
│   └── inference/          # inference_cli (step4)
├── GPT_SoVITS/             # 원본 모델 코드 (RVC-Boss 베이스)
│   └── pretrained_models/  # 베이스 weight (자동 다운로드, gitignored)
├── tools/                  # asr, voice-checker, super_res, voice_isolator, ...
└── data/
    ├── voice/{name}/       # 화자별 학습/추론 산출물 (bind mount 대상)
    └── models/             # 다운로드된 ASR 모델 등
```

---

## 요구 환경

| 항목 | 버전 |
|------|------|
| Python | 3.12 |
| CUDA | 12.6+ (호스트 NVIDIA driver) |
| GPU VRAM | 추론 6GB+ / 학습 12GB+ 권장 |
| 패키지 관리 | [uv](https://docs.astral.sh/uv/) |

---

## E2E 워크플로우

raw 오디오 → 학습 → 합성까지 한 흐름. 화자별 voice 디렉토리 `data/voice/{agent_id}/` 가 단위 — 디렉토리 이름이 곧 agent 식별자이며 API 의 `voice` 파라미터, `voice.yaml` 의 `name` 과 일치합니다.

### 1. 학습 의존성 설치

```bash
git clone <repo>
cd GPT-SoVITS-ko
uv sync --extra training --extra voice-checker
```

> `uv sync` 만 하면 추론 의존성만 들어갑니다. 학습 / 데이터 준비 / 검수까지 하려면 `training`, `voice-checker` extras 필수.
>
> uv workspace member 로 통합된 환경에서는 워크스페이스 루트에서 `uv sync --package gpt-sovits --extra training --extra voice-checker` — 서브 디렉토리 sync 는 다른 member 를 prune 합니다.

### 2. 화자 음성 준비

```bash
mkdir -p data/voice/{agent_id}/raw_audio
cp /path/to/recordings/*.{wav,mp3,flac} data/voice/{agent_id}/raw_audio/
```

권장: 1~5분 분량, 16bit, 44.1kHz 이상, 한 화자만 깨끗하게 녹음.

### 3. 파이프라인 실행

```bash
uv run python main.py pipeline \
  --voice-dir data/voice/{agent_id} \
  --version v2Pro \
  --output-text "안녕하세요 테스트 합성입니다"
```

**첫 실행 시 자동 다운로드** (총 5~7 GB, 네트워크 따라 10~30분):

| 항목 | 출처 | 단계 |
|---|---|---|
| Voice Isolator 1.5 | HuggingFace | step1-isolate |
| faster-whisper-large-v3 | HuggingFace | step1-asr |
| chinese-hubert-base | HuggingFace | step2-hubert |
| sv (eres2netv2) | HuggingFace | step2-sv (v2Pro/v2ProPlus) |
| s1v3.ckpt (GPT base) | HuggingFace | step3-train-gpt |
| s2G v2Pro / v2 / v3 / v4 | HuggingFace | step3-train-sovits |
| s2D discriminator | HuggingFace | step3-train-sovits |
| klue-roberta-large (한국어 BERT) | HuggingFace | step2-bert, 추론 |
| fast_langdetect lid.176.bin | HF (라이브러리 내장) | 추론 (언어 감지) |

→ **사전 다운로드 불필요**. 미리 받아두고 싶다면 [수동 사전 다운로드](#수동-사전-다운로드-선택) 참고.

### 4. 합성 요청

파이프라인 끝나면 `data/voice/{agent_id}/voice.yaml` 이 자동 생성됩니다. 서버 띄우고 합성:

```bash
uv run python main.py serve &
curl -X POST http://localhost:9880/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "gpt-sovits", "voice": "{agent_id}", "input": "안녕하세요", "text_lang": "ko"}' \
  --output out.wav
```

### 5. 학습 산출물 정리 (음질 확인 후)

```bash
# 삭제 대상 미리보기
uv run python main.py cleanup-voice --voice-dir data/voice/{agent_id} --dry-run

# 실제 정리 — voice.yaml 의 weight + ref_audio 만 남기고 회수
uv run python main.py cleanup-voice --voice-dir data/voice/{agent_id}

# 옵션
#   --keep-raw  : raw_audio/ 보존 (재학습 대비)
#   --keep-asr  : step1/04_asr/ 보존 (라벨 검수 결과 재사용)
```

학습 voice 하나당 step1~3 + logs 합쳐 보통 수 GB ~ 수십 GB. 음질 OK 판정 후 회수.

---

## 사용법 — 단계별

각 step 을 개별 실행할 수 있습니다 (디버깅 / 일부 재실행):

```bash
uv run python main.py step1 --voice-dir data/voice/{agent_id}
uv run python main.py step2 --voice-dir data/voice/{agent_id} --version v2Pro
uv run python main.py step3 --voice-dir data/voice/{agent_id} --version v2Pro
uv run python main.py step4 --voice-dir data/voice/{agent_id} --version v2Pro --output-text "..."
```

- GPT 학습은 검증 점수가 더 나아지지 않으면 스스로 멈추고, 점수가 가장 좋은 epoch 의 가중치만 남김. `--epochs` 는 GPT 에는 최대값, SoVITS 에는 학습할 횟수로 쓰임
- GPU memory 가 모자라면 `--batch-size` 를 줄일것

파이프라인 흐름:

```
raw_audio/                          (사용자 입력)
  ↓ isolate   (Voice Isolator, 48kHz)
step1/01_isolated/
  ↓ slice     (무음 슬라이싱, 32kHz)
step1/03_vocal/
  ↓ asr       (Whisper)             [← /review UI 로 검수]
step1/04_asr/
  ↓ get-text + get-bert + get-hubert + get-sv + get-semantic
step2/{version}/                    (전처리 피처)
  ↓ s1_train (GPT AR) + s2_train (SoVITS)
step3/{version}/                    (학습 weight)
  ↓ 검증 합성이 성공하면 weight 를 복사하고 voice.yaml 을 갱신
weights/{version}-{등록 시각}/       (합성에 쓰는 weight)
voice.yaml (available: true)
```

전체 명령 목록: `uv run python main.py --help`

### ASR 라벨 검수 UI

step1 또는 pipeline 실행 중에 백그라운드 서버가 자동으로 뜹니다:

```
http://localhost:9880/review
```

- 오디오 재생 + 파형
- pending → approved / rejected 상태 변경
- 텍스트 인라인 편집
- 감정 매핑

기본은 `pending` 모두 학습 데이터로 사용. `approved` 가 하나라도 있으면 그것만 사용 (rejected 제외).

---

## 운영 — Docker

### 빌드 (학습 / 추론 분리)

단일 Dockerfile, multi-stage `--target` 분기:

```bash
# 추론 전용 (CUDA base, ~7 GB, training dep 없음)
docker build --target infer -t gpt-sovits-ko:infer .

# 학습 + 추론 (CUDA cudnn-runtime, ~9 GB, 전체 dep)
docker build --target train -t gpt-sovits-ko:train .
```

`--target` 생략 시 `infer` 가 기본.

### 실행

`pretrained_models` / `data` / `logs` 는 bind mount — 이미지 stateless:

```bash
docker run -d --gpus all -p 9880:14983 \
  -v $PWD/data:/app/module-services/tts-service/GPT-SoVITS-ko/data \
  -v $PWD/GPT_SoVITS/pretrained_models:/app/module-services/tts-service/GPT-SoVITS-ko/GPT_SoVITS/pretrained_models \
  -v $PWD/logs:/app/module-services/tts-service/GPT-SoVITS-ko/logs \
  gpt-sovits-ko:infer
```

### 모드 차이

| 환경변수 | 이미지 | 동작 |
|---|---|---|
| `TTS_MODE=infer` | infer | `serve` / `cleanup-voice` 만 허용. 학습 명령은 즉시 거부 |
| `TTS_MODE=train` | train | 모든 명령 허용 |

추론 컨테이너에서 학습 명령을 호출하면 친절한 안내 후 종료 (exit code 2) — extras 부재로 인한 깊은 ModuleNotFoundError 회피.

### 학습은 train 이미지에서

```bash
docker run --rm --gpus all \
  -v $PWD/data:/app/module-services/tts-service/GPT-SoVITS-ko/data \
  -v $PWD/GPT_SoVITS/pretrained_models:/app/module-services/tts-service/GPT-SoVITS-ko/GPT_SoVITS/pretrained_models \
  gpt-sovits-ko:train \
  python main.py pipeline --voice-dir data/voice/{agent_id} --version v2Pro --output-text "테스트"
```

호스트와 컨테이너의 monorepo 경로를 동일하게 맞췄기 때문에 bind mount 가 1:1.

---

## API

### `POST /v1/audio/speech` — 합성 (OpenAI 호환)

OpenAI `audio.speech.create` 와 같은 요청 · 응답 · 오류 형식이다. 확장 필드는 OpenAI SDK 의 `extra_body` 로 보내면 최상위 키로 합쳐진다.

| 파라미터 | 타입 | 필수 | 설명 |
|----------|------|:----:|------|
| `model` | string | O | 받기만 하고 쓰지 않는다 (모델이 하나) |
| `input` | string | O | 합성할 텍스트 |
| `voice` | string | O | Voice Profile 이름 |
| `response_format` | string | - | `mp3`(기본) / `wav` / `aac` / `pcm` |
| `speed` | float | - | 0.25 ~ 4.0, 기본 1.0 |
| `stream_format` | string | - | `audio`(기본, 완성된 본문 한 번) / `sse` (`speech.audio.delta` · `speech.audio.done` 이벤트) |
| `emotion` | string | - | 확장. 말투를 가져올 voice 의 감정 프리셋 (기본: `default`) |
| `style_voice` | string | - | 확장. 말투를 가져올 Voice Profile 이름 (기본: `voice` 와 같음). `voice` 와 `version` 이 같아야 하고 `v3` · `v4` 는 지원하지 않음 |
| `word_timestamps` | bool | - | 확장. 단어별 시작 · 끝 시각을 `speech.audio.words` 이벤트로 함께 받음 (기본: `false`). `stream_format` 이 `sse` 일 때만 쓸 수 있고 `v3` · `v4` 는 지원하지 않음 |
| `text_lang` | string | - | 확장. `ko` / `ja` / `en` / `auto` (기본: `ko`) |
| `seed` · `temperature` · `top_k` 등 | | - | 확장. 합성 파라미터 (Swagger 참조) |

오류는 `{"error": {"message", "type", "param", "code"}}` 형식이다.

`speech.audio.delta` 의 음성을 받은 순서대로 이어 붙이면 `response_format` 형식의 음성 하나가 됨. `wav` 의 header 는 첫 조각에만 있음.

`speech.audio.words` 이벤트는 같은 조각의 `speech.audio.delta` 바로 앞에 옴. `mp3` · `aac` 는 마지막에 `speech.audio.words` 없는 `speech.audio.delta` 가 하나 더 올 수 있음. 시각은 전체 음성의 처음부터 센 초이고, `word` 는 앞뒤 문장부호를 뺀 글임. 일본어는 띄어쓰기가 없어 구절 단위로 나옴.

```json
{"type": "speech.audio.words", "sample_rate": 32000, "words": [{"word": "안녕하세요", "start": 0.065, "end": 0.83}]}
```

### 그 외

| 엔드포인트 | 설명 |
|-----------|------|
| `GET /voices` | Voice 목록, 지금 올라가 있는 음색 voice · 말투 voice |
| `GET /voices/{name}` | Voice 상세 |
| `GET /voices/{name}/emotions` · `DELETE /voices/{name}/emotions` | 감정 목록 · 삭제 |
| `PUT /voices/{name}/emotions/{emotion}` | 라벨 음성을 감정으로 등록 (`label_index`) |
| `POST /voices/{name}/emotions/{emotion}/upload` | 음성 파일을 올려 감정으로 등록 (`file` · `ref_text`) |
| `GET /voices/{name}/labels` | ASR 라벨 + 통계 |
| `POST /voices` · `POST /voices/reload` | voice 폴더 생성 · voice 재스캔 |
| `POST /voices/{name}/dataset/{stage}/files` · `DELETE /voices/{name}/dataset/{stage}/files` | 단계 폴더에 파일 올리기 · 지우기 (단계마다 받는 확장자가 다름 — `GET /voices/{name}/dataset` 의 `accepts`) |
| `POST /voices/{name}/cleanup` | 학습 산출물 정리 (`dry_run` 으로 미리보기) |
| `GET /voices/{name}/dataset` | 학습 단계별 산출물 요약 (파일 수 · 용량) |
| `GET /voices/{name}/dataset/{stage}/files` | 단계 폴더의 파일 목록 · 내용 (오디오 · 텍스트) |
| `GET /voices/{name}/dataset/text` · `semantic` · `curves` | step2 음소 · semantic 토큰 · 학습 곡선 |
| `POST /jobs` · `GET /jobs` · `GET /jobs/{id}` | 파이프라인 job 등록 · 목록 · 상태 |
| `GET /jobs/{id}/log` · `POST /jobs/{id}/cancel` | job 로그 읽기 · 취소 |
| `GET /voice-checker/model` | Voice Checker 분류 모델 현황 |
| `GET /review` | ASR 라벨 검수 UI |
| `GET /health` | 헬스 체크 |
| `GET /metrics` | Prometheus 메트릭 |

대기 · 실행 중인 job 이 있는 voice 의 자료를 바꾸거나, 자료를 바꾸는 중인 voice 에 job 을 등록하면 `409` 를 돌려줌. `DELETE /voices` 는 `200` 으로 답하고 지우지 못한 voice 를 `failed` 에 담음.

자세한 스키마는 서버 실행 후 `http://localhost:9880/docs` (Swagger).

---

## Voice Profile

`data/voice/{name}/voice.yaml` — step4 (또는 pipeline) 완료 시 자동 생성.

```yaml
name: {agent_id}
version: v2Pro
ref_lang: ko
gpt_weights: weights/v2Pro-{등록 시각}/{agent_id}-e5.ckpt
sovits_weights: weights/v2Pro-{등록 시각}/{agent_id}_e4_s152.pth
available: true
emotions:
  default:
    ref_audio: step1/03_vocal/normal_001.flac
    ref_text: "평범한 톤의 참조 텍스트"
  happy:
    ref_audio: step1/03_vocal/cheerful_003.flac
    ref_text: "기쁜 톤의 참조 텍스트"
```

감정 추가는 API (`PUT /voices/{name}/emotions/{emotion}` · `POST /voices/{name}/emotions/{emotion}/upload`) 또는 yaml 직접 편집.

---

## 지원 모델 버전

| 버전 | 아키텍처 | 특징 |
|------|---------|------|
| `v2` | VITS | 한국어 기본 |
| **`v2Pro`** | VITS + SV | v2 비용으로 v3급 유사도 (권장) |
| `v2ProPlus` | VITS + SV (확장) | v2Pro 의 더 큰 모델 |
| `v3` / `v4` | CFM / DiT | 감정 표현 우수, 더 무거움 |

`--version v2Pro` 가 가장 균형 잡힘. v3/v4 는 super_res (24k→48k) 가 함께 사용됩니다.

---

## 설정

`config.yaml` 의 주요 키 (전체는 `src/config/config.py` 참조):

```yaml
service:
  host: 0.0.0.0
  port: 14983
  voices_dir: data/voice          # voice 디렉토리 root

voice_checker:                     # 선택 — CNN 품질 분류기 (학습 후 활성화)
  inference:
    model_path: data/voice-checker/models/best_model.pth
```

환경변수:

| 변수 | 의미 |
|---|---|
| `TTS_MODE` | `infer` 면 학습 명령 거부. Docker stage 가 자동 설정 |
| `TTS_JOBS_DIR` | 파이프라인 job 의 상태와 로그를 보관하는 폴더 |
| `TTS_MODEL_IDLE_UNLOAD_SECONDS` | 마지막 합성 이후 이 시간(초)이 지나면 모델을 VRAM 에서 내린다. `0` 이면 내리지 않는다 |
| `TTS_SERVICE_CONFIG` | 로드된 config.yaml 절대경로 (서브프로세스에 전달용) |

---

## 수동 사전 다운로드 (선택)

자동 다운로드를 미리 받아두고 싶거나 인터넷 없는 환경이라면, 다른 머신에서 받아서 `GPT_SoVITS/pretrained_models/` 통째 복사:

```bash
# 같은 LAN 의 학습 서버에서 (예시)
rsync -avhP --inplace \
  user@server:/path/to/GPT-SoVITS-ko/GPT_SoVITS/pretrained_models/ \
  ./GPT_SoVITS/pretrained_models/
```

원본 출처는 HuggingFace `lj1995/GPT-SoVITS` 등 — 자동 다운로드 코드 (`tools/utils/download.py`) 와 동일한 repo.

### 한국어 BERT

| 항목 | 값 |
|---|---|
| 이름 | `klue-roberta-large` |
| 위치 | `GPT_SoVITS/pretrained_models/klue-roberta-large/` |
| 출처 | HuggingFace `klue/roberta-large` (약 1.3GB) |
| license | CC BY-SA 4.0 (KLUE 공식 repository 기준) |
| 필요한 file | `config.json` `model.safetensors` `special_tokens_map.json` `tokenizer.json` `tokenizer_config.json` `vocab.txt` |

```bash
uv run hf download klue/roberta-large \
  config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt \
  --local-dir GPT_SoVITS/pretrained_models/klue-roberta-large
```

---

## 자주 막히는 곳

- **`ModuleNotFoundError: faster_whisper / peft / voice_isolation`**: `uv sync --extra training --extra voice-checker` 가 누락됐습니다.
- **추론 컨테이너에서 학습 명령 거부됨**: 정상 동작. `gpt-sovits-ko:train` 이미지로 실행하세요.
- **첫 step1 이 매우 느림**: 자동 다운로드 (Voice Isolator/Whisper) 중. 두 번째부터는 빠릅니다.
- **slice 가 `LeftoverSlicesError` 로 멈춤**: `step1/03_vocal/` 에 같은 원본을 다르게 자른 이전 조각이 남아 있음. 이전 조각을 지우거나 옮긴 뒤 다시 실행하세요.
- **`v3/v4` 추론 시 super_res 에러**: `tools/audio/super_res.py` 의 sys.path 가 `tools/audio/AP_BWE_main/` 를 찾는데 실제 위치는 `tools/AP_BWE_main/`. v3/v4 사용 안 하면 무관 (알려진 이슈).
- **uv workspace 환경에서 다른 member 가 깨짐**: 서브디렉토리에서 sync 시 prune 발생. 워크스페이스 통합 환경에서는 루트에서 `--package gpt-sovits` 명시.

---

## 라이선스

MIT License.

[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) (MIT, © 2024 RVC-Boss) 기반. 원본 코드는 `GPT_SoVITS/`, `tools/audio/`, `tools/asr/` 에. BigVGAN (`GPT_SoVITS/BigVGAN/`) 은 NVIDIA MIT + 하위 라이선스 (`incl_licenses/` 참조). AP-BWE (`tools/AP_BWE_main/`) 는 MIT.
