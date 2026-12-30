# Voice Checker

오디오 품질 이진 분류(good/bad) CNN 모델. TTS Service의 ASR 라벨 자동 승인에 사용된다.

## 핵심 기술

| 영역 | 기술 |
|------|------|
| 모델 | AudioQualityCNN (Mel Spectrogram 기반) |
| 학습 | PyTorch, torchaudio |
| 증강 | Time/Frequency Masking, Noise Injection |
| 라벨링 UI | 메인 server 의 `/voice-checker/labeling` |

## 실행

GPT-SoVITS-ko 의 root 에서 실행할것. 라벨은 `data/voice/{agent_id}/quality_labels.json` 에 저장됨.

```bash
# 오디오 파일을 voice 의 step1/03_vocal 에 수집
uv run python tools/voice-checker/main.py import /path/to/audio/files --voice-dir data/voice/{agent_id}

# 라벨링 UI (http://localhost:8000/voice-checker/labeling)
uv run python main.py serve

# CNN 모델 학습
uv run python tools/voice-checker/main.py train --voice-dir data/voice/{agent_id}

# 품질 예측
uv run python tools/voice-checker/main.py predict /path/to/audio.wav
uv run python tools/voice-checker/main.py predict /path/to/audio/dir -t 0.7    # 임계값 지정
```

## 워크플로

```
오디오 수집 (import) → 라벨링 UI (serve) → 모델 학습 (train) → TTS Service 연동 (predict)
```

## 설정

root 의 `config.yaml` 에서 `voice_checker` 섹션을 읽음. 하위 섹션: `audio`, `training`, `augmentation`, `inference`. 학습한 모델은 `inference.model_path` 에 저장됨.
