# GNM AI Conversational Companion Prototype

GNM Head 기반 **AI 대화 상대(LLM + TTS + 립싱크 + 실시간 표정 아바타)** 프로토타입입니다.

## 구성

```text
examples/ai_companion/
├── backend/
│   ├── server.py      # 표준 라이브러리 기반 HTTP 서버 (Gemini API + 데모 모드)
│   ├── lipsync.py     # 한글 자모/영문 텍스트 → OpenXR 블렌드셰이프 타임라인 생성기 (30fps)
│   └── gnm_bridge.py  # 실제 gnm.shape (ExpressionSampler, OpenXRConversion, GNM Head) 연동 어댑터
├── frontend/
│   └── index.html     # 실시간 3D 아바타, 블렌드셰이프 모니터, 브라우저 Web Speech TTS
└── README.md
```

## 빠른 실행

별도 패키지 설치 없이 Python 3.12+만으로 바로 실행됩니다.

### 1. 데모 모드로 실행 (API 키 없음)

```bash
python3 examples/ai_companion/backend/server.py --port 8765
```

브라우저에서 `http://127.0.0.1:8765`를 열면 내장 데모 응답기 + 한글/영문 립싱크 + 브라우저 TTS로 즉시 체험할 수 있습니다.

### 2. Gemini API 연동 실행

```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
# 선택: 모델 변경 (기본값: gemini-2.5-flash)
# export GEMINI_MODEL="gemini-2.5-flash"

python3 examples/ai_companion/backend/server.py --port 8765
```

LLM은 구조화된 JSON(`{"reply", "emotion", "intensity"}`)으로 응답하며, 백엔드가 이를 30fps 블렌드셰이프 타임라인으로 변환해 프론트엔드로 전달합니다.

### 3. 실제 GNM Head 모델 연동 (`--load-gnm`)

`google-gnm` 패키지가 설치된 환경에서는 `--load-gnm` 옵션으로 `GNMHeadBridge`를 활성화할 수 있습니다.

```bash
pip install -e ".[shape-all]"
python3 examples/ai_companion/backend/server.py --port 8765 --load-gnm
```

`backend/gnm_bridge.py`는 다음 공식 API를 사용합니다.
- `gnm.shape.gnm_numpy.GNM.from_remote(GNMMajorVersion.V4, GNMShapeVariant.HEAD)`
- `gnm.shape.semantic_sampler.ExpressionSampler`
- `gnm.shape.conversion.openxr.openxr_conversion.OpenXRConversion.from_remote(GNMMajorVersion.V4)`

## 확장 가이드

1. **고품질 TTS 교체**: 현재 프론트엔드는 브라우저 내장 `speechSynthesis`를 사용합니다. Gemini TTS / ElevenLabs / Google Cloud TTS 등으로 교체하면 훨씬 자연스러운 음성을 얻을 수 있습니다.
2. **오디오 기반 립싱크**: `lipsync.py`의 텍스트/음소 매핑 대신 TTS 오디오의 음소 타임스탬프나 Audio2Face류 모델 출력을 그대로 `frames` 포맷으로 넘기면 정밀도가 올라갑니다.
3. **실제 GNM 메쉬 렌더러**: `GNMHeadBridge.evaluate_head_vertices(...)`로 계산한 버텍스(또는 OpenXR 68 블렌드셰이프 GLB로 익스포트한 GNM Head 모델)를 Three.js `morphTargetInfluences`로 구동하면 실제 GNM 토폴로지로 대화할 수 있습니다.
