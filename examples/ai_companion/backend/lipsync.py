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

"""Lightweight Korean/English text-to-viseme and emotion blendshape generator.

Produces timed OpenXR-aligned facial blendshape frames at a fixed FPS so the
web avatar and (optionally) ``gnm.shape.conversion.openxr.OpenXRConversion``
can be driven directly without requiring an external lip-sync model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

# Subset of OpenXR facial expression names (using GNM's naming convention).
BLENDSHAPE_KEYS: tuple[str, ...] = (
    'jaw_drop',
    'lips_toward',
    'mouth_funnel',
    'mouth_stretch',
    'lips_closed',
    'smile',
    'frown',
    'brow_raise',
    'brow_furrow',
    'eyes_closed_l',
    'eyes_closed_r',
    'cheek_squint',
)

# Emotion presets aligned with gnm.shape.semantic_sampler.Expression labels.
EMOTION_PRESETS: dict[str, dict[str, float]] = {
    'neutral': {},
    'happy': {
        'smile': 0.72,
        'cheek_squint': 0.45,
        'brow_raise': 0.18,
    },
    'smile_wide': {
        'smile': 0.95,
        'mouth_stretch': 0.35,
        'cheek_squint': 0.55,
    },
    'surprise': {
        'brow_raise': 0.92,
        'jaw_drop': 0.28,
        'mouth_funnel': 0.30,
    },
    'disgust': {
        'brow_furrow': 0.65,
        'frown': 0.50,
        'cheek_squint': 0.45,
    },
    'squint': {
        'cheek_squint': 0.80,
        'brow_furrow': 0.40,
        'eyes_closed_l': 0.25,
        'eyes_closed_r': 0.25,
    },
    'pucker': {
        'lips_toward': 0.85,
        'mouth_funnel': 0.60,
    },
    'corners_down': {
        'frown': 0.75,
        'brow_furrow': 0.45,
    },
    'wink_left': {
        'eyes_closed_l': 0.95,
        'smile': 0.45,
    },
    'wink_right': {
        'eyes_closed_r': 0.95,
        'smile': 0.45,
    },
}

# Hangul compatibility tables for syllable decomposition.
_HANGUL_BASE = 0xAC00
_HANGUL_END = 0xD7A3
_CHOSEONG = (
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ',
    'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
)
_JUNGSEONG = (
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ',
    'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
)
_JONGSEONG = (
    '', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ',
    'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ',
    'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
)

_LABIAL_CONSONANTS = frozenset({'ㅁ', 'ㅂ', 'ㅃ', 'ㅍ', 'm', 'b', 'p'})

_VOWEL_SHAPES: dict[str, dict[str, float]] = {
    # Korean vowels
    'ㅏ': {'jaw_drop': 0.78, 'mouth_stretch': 0.15},
    'ㅑ': {'jaw_drop': 0.74, 'mouth_stretch': 0.28},
    'ㅓ': {'jaw_drop': 0.56, 'mouth_funnel': 0.25},
    'ㅕ': {'jaw_drop': 0.52, 'mouth_funnel': 0.22, 'mouth_stretch': 0.16},
    'ㅗ': {'jaw_drop': 0.26, 'mouth_funnel': 0.78, 'lips_toward': 0.55},
    'ㅛ': {'jaw_drop': 0.28, 'mouth_funnel': 0.70, 'lips_toward': 0.48},
    'ㅜ': {'jaw_drop': 0.18, 'mouth_funnel': 0.85, 'lips_toward': 0.82},
    'ㅠ': {'jaw_drop': 0.20, 'mouth_funnel': 0.80, 'lips_toward': 0.76},
    'ㅡ': {'jaw_drop': 0.10, 'mouth_stretch': 0.65},
    'ㅣ': {'jaw_drop': 0.16, 'mouth_stretch': 0.80},
    'ㅐ': {'jaw_drop': 0.54, 'mouth_stretch': 0.50},
    'ㅔ': {'jaw_drop': 0.44, 'mouth_stretch': 0.58},
    'ㅒ': {'jaw_drop': 0.50, 'mouth_stretch': 0.55},
    'ㅖ': {'jaw_drop': 0.40, 'mouth_stretch': 0.62},
    'ㅘ': {'jaw_drop': 0.62, 'mouth_funnel': 0.42, 'lips_toward': 0.30},
    'ㅙ': {'jaw_drop': 0.48, 'mouth_funnel': 0.35, 'mouth_stretch': 0.38},
    'ㅚ': {'jaw_drop': 0.26, 'mouth_funnel': 0.60, 'lips_toward': 0.40},
    'ㅝ': {'jaw_drop': 0.50, 'mouth_funnel': 0.48, 'lips_toward': 0.38},
    'ㅞ': {'jaw_drop': 0.40, 'mouth_funnel': 0.35, 'mouth_stretch': 0.42},
    'ㅟ': {'jaw_drop': 0.18, 'mouth_funnel': 0.50, 'lips_toward': 0.45},
    'ㅢ': {'jaw_drop': 0.14, 'mouth_stretch': 0.70},
    # English vowels
    'a': {'jaw_drop': 0.74, 'mouth_stretch': 0.18},
    'e': {'jaw_drop': 0.40, 'mouth_stretch': 0.62},
    'i': {'jaw_drop': 0.18, 'mouth_stretch': 0.76},
    'o': {'jaw_drop': 0.30, 'mouth_funnel': 0.78, 'lips_toward': 0.50},
    'u': {'jaw_drop': 0.20, 'mouth_funnel': 0.82, 'lips_toward': 0.76},
}


@dataclass
class VisemeEvent:
  """Timed target blendshape pose for a syllable/character."""

  start_s: float
  duration_s: float
  weights: dict[str, float]


def _empty_weights() -> dict[str, float]:
  return {k: 0.0 for k in BLENDSHAPE_KEYS}


def _decompose_char(ch: str) -> tuple[str | None, str | None, str | None]:
  """Splits a Hangul syllable into (cho, jung, jong), else returns lower."""
  code = ord(ch)
  if _HANGUL_BASE <= code <= _HANGUL_END:
    offset = code - _HANGUL_BASE
    jong = offset % 28
    jung = ((offset - jong) // 28) % 21
    cho = ((offset - jong) // 28) // 21
    return _CHOSEONG[cho], _JUNGSEONG[jung], _JONGSEONG[jong] or None
  return None, ch.lower(), None


def text_to_viseme_events(text: str) -> tuple[list[VisemeEvent], float]:
  """Converts Korean/English text into a sequence of timed viseme events."""
  events: list[VisemeEvent] = []
  t = 0.0

  for ch in text:
    if ch.isspace():
      events.append(VisemeEvent(t, 0.06, _empty_weights()))
      t += 0.06
      continue
    if ch in ',;:':
      events.append(VisemeEvent(t, 0.16, _empty_weights()))
      t += 0.16
      continue
    if ch in '.!?…':
      events.append(VisemeEvent(t, 0.28, _empty_weights()))
      t += 0.28
      continue

    cho, jung, jong = _decompose_char(ch)
    is_hangul = cho is not None
    base_dur = 0.145 if is_hangul else 0.085

    if cho in _LABIAL_CONSONANTS:
      closed = _empty_weights()
      closed['lips_closed'] = 0.90
      events.append(VisemeEvent(t, 0.045, closed))
      t += 0.045

    shape = _empty_weights()
    if jung in _VOWEL_SHAPES:
      shape.update(_VOWEL_SHAPES[jung])
    elif jung in _LABIAL_CONSONANTS:
      shape['lips_closed'] = 0.85
    elif jung in {'f', 'v'}:
      shape['jaw_drop'] = 0.12
      shape['lips_closed'] = 0.45
    elif jung and jung.isalnum():
      shape['jaw_drop'] = 0.24
      shape['mouth_stretch'] = 0.20

    events.append(VisemeEvent(t, base_dur, shape))
    t += base_dur

    if jong in _LABIAL_CONSONANTS:
      closed = _empty_weights()
      closed['lips_closed'] = 0.78
      events.append(VisemeEvent(t, 0.04, closed))
      t += 0.04

  # Trailing neutral settle frame.
  events.append(VisemeEvent(t, 0.20, _empty_weights()))
  total_duration = t + 0.20
  return events, total_duration


def generate_lipsync_timeline(
    text: str,
    *,
    emotion: str = 'neutral',
    intensity: float = 0.8,
    fps: int = 30,
) -> dict[str, Any]:
  """Builds a smoothed 30fps blendshape timeline combining visemes & emotion."""
  events, total_duration = text_to_viseme_events(text)
  emotion_key = emotion.lower().strip()
  emotion_base = EMOTION_PRESETS.get(emotion_key, {})
  clamped_intensity = max(0.0, min(1.0, float(intensity)))

  num_frames = max(1, int(math.ceil(total_duration * fps)))
  dt = 1.0 / fps
  alpha = 0.45  # Exponential smoothing factor for organic motion.
  current = _empty_weights()
  frames: list[dict[str, Any]] = []
  event_idx = 0

  for i in range(num_frames):
    t = i * dt
    while event_idx < len(events) - 1 and t >= (
        events[event_idx].start_s + events[event_idx].duration_s
    ):
      event_idx += 1

    target = _empty_weights()
    # Apply viseme target.
    viseme_w = events[event_idx].weights
    for k, v in viseme_w.items():
      target[k] = v

    # Layer emotion preset without clamping jaw speech motion excessively.
    for k, v in emotion_base.items():
      target[k] = min(1.0, target[k] + v * clamped_intensity)

    # Periodic subtle natural blink.
    blink_phase = t % 3.6
    if 3.35 <= blink_phase <= 3.52:
      blink_val = math.sin(((blink_phase - 3.35) / 0.17) * math.pi)
      target['eyes_closed_l'] = max(target['eyes_closed_l'], blink_val)
      target['eyes_closed_r'] = max(target['eyes_closed_r'], blink_val)

    for k in BLENDSHAPE_KEYS:
      current[k] = current[k] + alpha * (target[k] - current[k])

    # Subtle speech-correlated head motion (radians).
    head_pitch = -0.04 * math.sin(t * 2.4) + 0.05 * current['jaw_drop']
    head_yaw = 0.05 * math.sin(t * 1.1)

    frames.append({
        't': round(t, 4),
        'weights': {k: round(current[k], 4) for k in BLENDSHAPE_KEYS},
        'head_rotation': [round(head_pitch, 4), round(head_yaw, 4), 0.0],
    })

  return {
      'fps': fps,
      'duration': round(total_duration, 3),
      'emotion': emotion_key if emotion_key in EMOTION_PRESETS else 'neutral',
      'intensity': clamped_intensity,
      'keys': list(BLENDSHAPE_KEYS),
      'frames': frames,
  }
