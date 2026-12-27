#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-dependency HTTP backend for the GNM AI Conversational Companion.

Serves the web avatar frontend and provides:
  * GET  /api/health  -> Runtime status (Gemini API key, GNM bridge state)
  * POST /api/chat    -> LLM response (Gemini API or local demo fallback)
                         + structured emotion + 30fps lip-sync blendshape frames

Run locally:
    export GEMINI_API_KEY="your-key"   # optional; runs in demo mode if unset
    python3 examples/ai_companion/backend/server.py --port 8765
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from typing import Any
import urllib.error
import urllib.request

# Ensure sibling imports work when executed directly as a script.
_BACKEND_DIR = Path(__file__).resolve().parent
_FRONTEND_DIR = _BACKEND_DIR.parent / 'frontend'
if str(_BACKEND_DIR) not in sys.path:
  sys.path.insert(0, str(_BACKEND_DIR))

import gnm_bridge  # noqa: E402
import lipsync  # noqa: E402

ALLOWED_EMOTIONS = tuple(lipsync.EMOTION_PRESETS.keys())
DEFAULT_GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')

SYSTEM_INSTRUCTION = (
    '당신은 3D GNM Head 아바타로 대화하는 친근한 AI 대화 상대입니다. '
    '답변은 자연스럽고 간결한 구어체(1~2문장)로 작성하세요. '
    '반드시 다음 JSON 스키마로만 응답하세요: '
    '{"reply": "답변 문자열", "emotion": "감정", "intensity": 0.0~1.0}. '
    f'emotion 값은 다음 중 하나만 선택하세요: {", ".join(ALLOWED_EMOTIONS)}.'
)


def _call_gemini_api(
    user_message: str,
    history: list[dict[str, str]],
    *,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
) -> dict[str, Any]:
  """Calls the Gemini REST API with structured JSON output."""
  url = (
      f'https://generativelanguage.googleapis.com/v1beta/models/'
      f'{model}:generateContent?key={api_key}'
  )

  contents: list[dict[str, Any]] = []
  for turn in history[-8:]:
    role = 'user' if turn.get('role') == 'user' else 'model'
    text = str(turn.get('text', '')).strip()
    if text:
      contents.append({'role': role, 'parts': [{'text': text}]})
  contents.append({'role': 'user', 'parts': [{'text': user_message}]})

  payload = {
      'system_instruction': {'parts': [{'text': SYSTEM_INSTRUCTION}]},
      'contents': contents,
      'generationConfig': {
          'temperature': 0.7,
          'responseMimeType': 'application/json',
          'responseSchema': {
              'type': 'OBJECT',
              'properties': {
                  'reply': {'type': 'STRING'},
                  'emotion': {'type': 'STRING', 'enum': list(ALLOWED_EMOTIONS)},
                  'intensity': {'type': 'NUMBER'},
              },
              'required': ['reply', 'emotion', 'intensity'],
          },
      },
  }

  req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode('utf-8'),
      headers={'Content-Type': 'application/json'},
      method='POST',
  )
  with urllib.request.urlopen(req, timeout=20) as resp:
    body = json.loads(resp.read().decode('utf-8'))

  raw_text = body['candidates'][0]['content']['parts'][0]['text']
  parsed = json.loads(raw_text)
  emotion = str(parsed.get('emotion', 'neutral')).lower()
  if emotion not in lipsync.EMOTION_PRESETS:
    emotion = 'neutral'
  return {
      'reply': str(parsed.get('reply', '')).strip() or '네, 잘 들었어요!',
      'emotion': emotion,
      'intensity': max(0.0, min(1.0, float(parsed.get('intensity', 0.75)))),
      'source': f'gemini:{model}',
  }


def _demo_reply(user_message: str) -> dict[str, Any]:
  """Deterministic Korean/English demo responder when GEMINI_API_KEY is unset."""
  msg = user_message.lower()
  if any(k in msg for k in ('안녕', 'hello', 'hi', '반가')):
    return {
        'reply': '안녕하세요! 저는 GNM Head 기반의 3D AI 대화 상대예요. 반갑습니다!',
        'emotion': 'happy',
        'intensity': 0.85,
        'source': 'demo',
    }
  if any(k in msg for k in ('놀라', '와', '대박', 'wow', 'really', '진짜')):
    return {
        'reply': '오! 정말 놀라운 소식이네요. 좀 더 자세히 들려주실래요?',
        'emotion': 'surprise',
        'intensity': 0.9,
        'source': 'demo',
    }
  if any(k in msg for k in ('웃', '기뻐', '행복', '좋아', 'smile', 'happy')):
    return {
        'reply': '기분이 좋으시다니 저까지 덩달아 기뻐지네요!',
        'emotion': 'smile_wide',
        'intensity': 0.9,
        'source': 'demo',
    }
  if any(k in msg for k in ('윙크', 'wink')):
    return {
        'reply': '짠! 윙크 한 번 해볼게요. 잘 보이나요?',
        'emotion': 'wink_left',
        'intensity': 0.95,
        'source': 'demo',
    }
  if any(k in msg for k in ('슬퍼', '속상', '힘들', '피곤', 'sad', 'tired')):
    return {
        'reply': '많이 힘드셨군요. 잠깐 쉬어가면서 천천히 이야기해요.',
        'emotion': 'corners_down',
        'intensity': 0.7,
        'source': 'demo',
    }
  if any(k in msg for k in ('gnm', '모델', '원리', '어떻게')):
    return {
        'reply': '음성을 음소별 입 모양과 감정 블렌드셰이프로 바꿔서 GNM Head 표정을 실시간으로 구동하고 있어요.',
        'emotion': 'happy',
        'intensity': 0.65,
        'source': 'demo',
    }
  return {
      'reply': f'"{user_message}"라고 말씀하셨군요! 지금은 데모 모드로 답하고 있어요. GEMINI_API_KEY를 설정하면 실제 LLM과 대화할 수 있습니다.',
      'emotion': 'neutral',
      'intensity': 0.5,
      'source': 'demo',
  }


def make_handler(bridge: gnm_bridge.GNMHeadBridge, api_key: str | None):
  """Creates an HTTP request handler bound to the GNM bridge and API key."""

  class CompanionHandler(SimpleHTTPRequestHandler):
    """Serves static frontend assets and JSON API endpoints."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      super().__init__(*args, directory=str(_FRONTEND_DIR), **kwargs)

    def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
      encoded = json.dumps(data, ensure_ascii=False).encode('utf-8')
      self.send_response(status)
      self.send_header('Content-Type', 'application/json; charset=utf-8')
      self.send_header('Content-Length', str(len(encoded)))
      self.send_header('Access-Control-Allow-Origin', '*')
      self.end_headers()
      self.wfile.write(encoded)

    def do_OPTIONS(self) -> None:  # noqa: N802
      self.send_response(HTTPStatus.NO_CONTENT)
      self.send_header('Access-Control-Allow-Origin', '*')
      self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
      self.send_header('Access-Control-Allow-Headers', 'Content-Type')
      self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
      if self.path == '/api/health':
        self._send_json({
            'ok': True,
            'llm_mode': 'gemini' if api_key else 'demo',
            'gemini_model': DEFAULT_GEMINI_MODEL if api_key else None,
            'gnm': bridge.status(),
            'emotions': list(ALLOWED_EMOTIONS),
        })
        return
      super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
      if self.path != '/api/chat':
        self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
        return

      try:
        length = int(self.headers.get('Content-Length', '0'))
        payload = json.loads(self.rfile.read(length).decode('utf-8'))
        user_message = str(payload.get('message', '')).strip()
        history = payload.get('history', [])
        if not user_message:
          self._send_json({'error': 'Empty message'}, status=HTTPStatus.BAD_REQUEST)
          return
      except (ValueError, json.JSONDecodeError) as exc:
        self._send_json({'error': f'Invalid JSON: {exc}'}, status=HTTPStatus.BAD_REQUEST)
        return

      if api_key:
        try:
          llm_result = _call_gemini_api(user_message, history, api_key=api_key)
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
          llm_result = _demo_reply(user_message)
          llm_result['warning'] = f'Gemini API fallback: {exc}'
      else:
        llm_result = _demo_reply(user_message)

      timeline = lipsync.generate_lipsync_timeline(
          llm_result['reply'],
          emotion=llm_result['emotion'],
          intensity=llm_result['intensity'],
          fps=30,
      )

      response = {
          'reply': llm_result['reply'],
          'emotion': llm_result['emotion'],
          'intensity': llm_result['intensity'],
          'source': llm_result['source'],
          'timeline': timeline,
          'gnm': bridge.status(),
      }
      if 'warning' in llm_result:
        response['warning'] = llm_result['warning']
      self._send_json(response)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
      sys.stderr.write('[gnm-companion] ' + (format % args) + '\n')

  return CompanionHandler


def main() -> None:
  parser = argparse.ArgumentParser(description='GNM AI Companion server')
  parser.add_argument('--host', default='127.0.0.1', help='Bind host')
  parser.add_argument('--port', type=int, default=8765, help='Bind port')
  parser.add_argument(
      '--load-gnm',
      action='store_true',
      help='Eagerly download/load GNM v4 Head models on startup',
  )
  args = parser.parse_args()

  api_key = os.environ.get('GEMINI_API_KEY')
  bridge = gnm_bridge.GNMHeadBridge(load_models=args.load_gnm)
  server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge, api_key))

  mode = f'Gemini ({DEFAULT_GEMINI_MODEL})' if api_key else 'Demo (set GEMINI_API_KEY for live LLM)'
  print(f'GNM AI Companion running at http://{args.host}:{args.port}')
  print(f'  LLM mode : {mode}')
  print(f'  GNM state: {bridge.status()}')
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print('\nShutting down.')
  finally:
    server.server_close()


if __name__ == '__main__':
  main()
