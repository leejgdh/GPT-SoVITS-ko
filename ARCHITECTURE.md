# GPT-SoVITS-ko 구조

한국어 음성 복제 TTS 임. 음성 자료로 화자 모델을 학습하는 CLI pipeline 과, 학습한 모델로 합성하는 REST API server 로 이루어짐.

## Entry point

| 위치 | 역할 |
|---|---|
| `main.py` | 모든 command 의 진입점. 인자가 없으면 `serve` |
| `src/cli/parser.py` | command 와 option 정의 |
| `src/server/app.py` | FastAPI app 조립 |

`TTS_MODE=infer` 인 image 에서는 학습 command 를 거부함.

## Folder

| 경로 | 책임 |
|---|---|
| `src/cli/` | 학습 단계의 순서와 실행 |
| `src/config/` | service 설정, `voice.yaml` 읽기 · 쓰기 |
| `src/dataset/` | 학습 단계별 file 위치와 받는 형식, 학습 자료 읽기 |
| `src/jobs/` | API 로 요청한 학습 작업의 종류 · 대기열 · 기록 |
| `src/server/` | API router, 합성 model 의 load · 해제, 접근 제어 |
| `src/server/speech/` | 합성 응답의 encoding · 스트리밍 event · 오류 형식 |
| `src/atomic_file.py` | 임시 file 에 쓴 뒤 원본과 교체 |
| `src/voices/` | voice 작업 folder, 학습용 음성의 인식(`speech_recognizer.py` · `auto_label.py`), 라벨 목록, 음질 라벨, voice 점유 관리, 합성에 쓰는 가중치 등록 · 정리 |
| `tools/model_versions.py` | 지원하는 model version 의 표 |
| `scripts/` | 단계별 실행 script (`data_preparation` · `preprocessing` · `training` · `inference` · `export`) |
| `tools/audio/` | 목소리 분리 engine(`voice_isolator.py`), 음성 읽기 · 자르기 |
| `tools/training/` | 학습 설정 생성, GPT 가중치 선택, 학습 공통 code |
| `tools/voice-checker/` | 음성 품질 판정 model |
| `GPT_SoVITS/` | TTS model 과 합성 engine (RVC-Boss/GPT-SoVITS 기반) |

## 의존 방향

```mermaid
flowchart LR
  main[main.py] --> cli[src/cli]
  cli --> server[src/server]
  cli --> voices[src/voices]
  cli -- subprocess --> scripts
  server --> jobs[src/jobs]
  server --> dataset[src/dataset]
  server --> voices
  server --> engine[GPT_SoVITS]
  jobs -- subprocess --> main
  voices --> config[src/config]
  voices --> dataset
  scripts --> training[tools/training]
  scripts --> engine
```

`_setup_paths.py` 가 `GPT_SoVITS/` 를 import 경로에 넣음.

## Data 흐름

```mermaid
flowchart TB
  raw[raw_audio] --> s1["step1: isolate → slice → asr → classify"]
  s1 --> text[get-text]
  text --> bert[get-bert]
  s1 --> audio["get-hubert → get-sv → get-semantic"]
  text --> gpt[train-gpt]
  bert --> gpt
  audio --> gpt
  text --> sovits[train-sovits]
  audio --> sovits
  gpt --> verify[step4 검증 합성]
  sovits --> verify
  verify --> weights["weights/ · voice.yaml"]
  weights --> api["POST /v1/audio/speech"]
```

voice 하나의 자료와 산출물은 모두 `data/voice/{name}/` 아래에 있음.

## Model version

버전별 사전 학습 가중치, 학습 설정 file, 가중치 file 의 식별 번호, 합성 설정은 `tools/model_versions.py` 의 `MODEL_VERSIONS` 에만 둠.

| 구분 | 버전 | 음성을 만드는 위치 |
|---|---|---|
| VITS | `v2` · `v2Pro` · `v2ProPlus` | `GPT_SoVITS/TTS_infer_pack/TTS.py` |
| flow matching | `v3` · `v4` · `v5dev` · `v5turbo` | `GPT_SoVITS/TTS_infer_pack/flow_synthesis.py` |

- flow matching 버전은 mel 을 만든 뒤 vocoder 로 음성을 만듦. `v3` 는 BigVGAN, 나머지는 48kHz HiFi-GAN 임
- `v5dev` · `v5turbo` 는 직전 조각의 끝부분을 다음 조각의 참조에 이어 붙이고, 여러 조각을 한 번에 묶어 합성하지 않음
- LoRA 가중치는 `GPT_SoVITS/module/lora.py` 로 기본 가중치에 합쳐서 load 함
- `v5dev` · `v5turbo` 의 SoVITS 는 LoRA 로 학습함. `v5turbo` 는 `--sovits-epochs` 를 지정할 때만 SoVITS 를 학습함. 지정하지 않으면 `GPT_SoVITS/pretrained_models/` 의 기본 가중치를 복사하지 않고 함께 씀

voice 하나가 여러 버전의 가중치를 가짐. `voice.yaml` 의 `versions` 에 버전별로 두고, 요청에 버전이 없을 때 쓰는 버전은 `default_version` 임.

## voice 점유

`src/voices/access.py` 가 voice 마다 학습 job 과 자료 편집 중 하나만 허용함.

| 상태 | 거절하는 요청 |
|---|---|
| 대기 · 실행 중인 job 이 있음 | upload, 삭제, 정리, 라벨 · 감정 수정 |
| 자료를 편집하는 중 | job 등록 |

- 같은 voice 의 편집끼리는 들어온 순서대로 처리함
- server 를 거친 요청만 대상임. CLI 로 직접 실행한 학습 command 는 포함하지 않음

## 글 나누기

| 위치 | 하는 일 |
|---|---|
| `GPT_SoVITS/TTS_infer_pack/text_segmentation_method.py` | 요청의 `text_split_method` 별로 글을 나눔 |
| `GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py` | 문장부호 정규화, 짧은 조각 합치기, 510자가 넘는 조각 나누기 |

- 일반 합성과 스트리밍 합성이 같은 결과를 씀
- 510자가 넘는 조각은 문장부호, 공백, 숫자 앞 순서로 자를 자리를 찾음
- 말할 글자가 없는 글은 일반 합성에서 1초 무음, 스트리밍에서 음성 없는 완료 event 가 됨

## 한국어 BERT

| 단계 | 위치 | 하는 일 |
|---|---|---|
| 발음 변환 | `GPT_SoVITS/text/korean.py` | 음소와 함께 글자별 음소 수(`word2ph`)를 만듦 |
| 특징 추출 | `GPT_SoVITS/feature_extractor/korean_bert.py` | 지원하는 BERT 목록, 글자별 특징을 음소 길이로 펼침 |
| 학습 전처리 | `scripts/preprocessing/get_bert.py` | `step2/{version}/05_bert/` 에 문장별 특징 저장 |
| GPT 학습 | `scripts/training/s1_train.py` | 특징을 읽어 학습하고 GPT 가중치에 BERT 이름을 기록 |
| 합성 | `GPT_SoVITS/TTS_infer_pack/TTS.py` | GPT 가중치에 기록된 BERT 를 load |

- BERT 이름이 기록되지 않은 가중치, 한국어가 아닌 글, `word2ph` 를 만들지 못한 글은 0 으로 채운 특징을 씀
- 512 token 이 넘는 글은 나눠서 특징을 뽑은 뒤 이어 붙임
- SoVITS 학습은 BERT 를 쓰지 않음

## 학습 종료

| 위치 | 하는 일 |
|---|---|
| `tools/training/sample_split.py` | 음성을 학습용과 검증용으로 나눔 |
| `GPT_SoVITS/AR/models/t2s_lightning_module.py` | epoch 마다 GPT 의 검증 loss 를 잼 |
| `tools/training/sovits_validation.py` | epoch 마다 SoVITS 의 검증 loss 를 잼 |
| `tools/training/best_weight.py` | 검증 loss 가 가장 낮은 epoch 의 가중치만 남기고 멈출 시점을 정함 |
| `tools/training/gpt_callbacks.py` | GPT 학습에서 `best_weight.py` 를 부름 |
| `tools/training/loop.py` | SoVITS 학습에서 `best_weight.py` 를 부름 |

- 검증용 비율 · 기다리는 epoch 수 · 최대 epoch 은 GPT 가 `GPT_SoVITS/configs/s1longer-v2.yaml`, SoVITS 가 `GPT_SoVITS/configs/s2*.json` 에 있음. flow matching 버전의 최대 epoch 은 `tools/training/config_builder.py` 에 있음
- 가장 낮은 검증 loss 와 가중치 경로는 학습 log folder 의 `best_weight.json` 에 기록함. 학습을 재개할 때 그 가중치 file 이 없으면 다시 찾음

## 말투 · 음색 선택

합성 요청의 `voice` 는 음색을, `style_voice` 는 말투를, `version` 은 두 voice 에서 쓸 가중치의 버전을 정함. `style_voice` 가 없으면 `voice` 와 같고, `version` 이 없으면 `voice` 의 `default_version` 임.

| 가져오는 곳 | 쓰는 것 | 정해지는 것 |
|---|---|---|
| `style_voice` | GPT 가중치, BERT, `emotion` 에 맞는 참조 음성 · 전사 | 길이, 쉬는 자리, 억양 |
| `voice` | SoVITS 가중치, 같은 이름의 감정 또는 `default` 참조 음성 | 음색, 음량, 음높이 |

- `src/server/context.py` 가 가중치 file 의 내용(sha256)을 비교해 달라진 쪽만 다시 올림. voice 가 달라도 내용이 같으면 올라가 있는 모델을 그대로 씀
- 두 voice 에 그 버전의 가중치가 모두 있어야 하고, 참조 음성의 전사와 음색을 한 묶음으로 쓰는 flow matching 버전은 지원하지 않음

## 참조 음성

`GPT_SoVITS/TTS_infer_pack/reference.py` 의 type 으로 나눠 보관하고, 아래 값이 바뀌면 다시 읽음.

| type | 담는 것 | 다시 읽는 기준 |
|---|---|---|
| `StyleReference` | 말투 참조 음성의 semantic token | file 의 경로 · 수정 시각 · 크기, SoVITS 의 codec |
| `TimbreReference` | 음색 참조 음성의 spectrogram · 화자 음성 | file 의 경로 · 수정 시각 · 크기, spectrogram 설정 |
| `PromptText` | 참조 문장의 음소 · BERT 특징 | 문장, 언어, model version, BERT |

## 단어 시각

`word_timestamps` 요청에서만 계산함. 합성 결과는 바뀌지 않음.

| 위치 | 하는 일 |
|---|---|
| `GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py` | 문장 조각을 언어별로 나눈 글과 글자별 음소 수를 남김 |
| `GPT_SoVITS/TTS_infer_pack/word_timing.py` | 원문 단어를 음소 범위에 맞추고, SoVITS 의 음소 attention 을 시간 순서대로 따라가 단어별 시각을 정함 |
| `GPT_SoVITS/TTS_infer_pack/TTS.py` | 조각별 시각을 전체 음성의 시각으로 옮겨 음성과 함께 돌려줌 |
| `src/server/speech/stream.py` | `speech.audio.words` 이벤트로 보냄 |
| `tools/tts-demo.html` | 파형과 단어 목록에 표시 |

- 숫자처럼 읽는 글이 원문과 다른 단어는 앞뒤의 같은 단어를 기준으로 짝지음
- 쉬는 자리의 단어 경계는 실제로 조용한 구간에 맞춤

## 합성 응답

| 위치 | 하는 일 |
|---|---|
| `src/server/routers/tts.py` | 요청 검증, voice 선택 |
| `src/server/speech/encoding.py` | 형식별 encoder 등록(`AUDIO_FORMATS`) |
| `src/server/speech/stream.py` | 합성 조각을 encoding 해 SSE event 로 보냄 |

- 스트리밍 요청 하나는 encoder 하나로 처음부터 끝까지 encoding 함
- WAV 스트리밍의 header 는 첫 조각에만 있고, 길이 값은 `0xFFFFFFFF` 임
- MP3 · AAC 는 encoder 에 남은 끝부분을 마지막 `speech.audio.delta` 로 보냄

## 외부 연동

| 대상 | 용도 |
|---|---|
| HuggingFace | 사전 학습 model · Voice Isolator 내려받기 |
| 음성 인식 server (whisper.cpp) | step1 에서 학습용 음성을 글로 옮김 (`POST /inference`) |
| agent-core | 합성 API 호출, 관리 화면에서 voice · 학습 작업 관리 |
| wake-word | 학습용 음성 합성 |
