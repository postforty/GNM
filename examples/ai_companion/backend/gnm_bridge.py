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

"""Optional adapter connecting the AI Companion to real ``gnm.shape`` models.

When ``google-gnm`` dependencies are installed and model weights are available
(or downloadable from the remote CDN), this bridge converts:
  * Emotion names -> PCA expression vectors via ``semantic_sampler.ExpressionSampler``
  * OpenXR 68 blendshape weights -> PCA expression vectors via ``OpenXRConversion``
  * PCA parameters + head/eye rotations -> 3D GNM Head vertices via ``gnm_numpy.GNM``

If ``gnm`` is not installed in the current environment, the bridge gracefully
reports ``available = False`` so the prototype server can run in lightweight
frontend-avatar mode.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  import numpy as np

logger = logging.getLogger(__name__)

# Mapping from prototype emotion names to gnm.shape.semantic_sampler.Expression.
_EMOTION_TO_GNM_NAME: dict[str, str] = {
    'happy': 'HAPPY',
    'smile_wide': 'SMILE_WIDE',
    'surprise': 'SURPRISE',
    'disgust': 'DISGUST',
    'squint': 'SQUINT',
    'pucker': 'PUCKER',
    'corners_down': 'CORNERS_DOWN',
    'wink_left': 'WINK_LEFT',
    'wink_right': 'WINK_RIGHT',
    'snarl': 'SNARL',
    'blow': 'BLOW',
    'funneler': 'FUNNELER',
}


class GNMHeadBridge:
  """Lazy wrapper around ``gnm.shape`` for driving a 3D GNM Head mesh."""

  def __init__(self, *, load_models: bool = False) -> None:
    self.available = False
    self._gnm_head: Any = None
    self._expr_sampler: Any = None
    self._openxr_converter: Any = None
    self._expression_enum: Any = None

    try:
      from gnm import gnm_specs  # pylint: disable=g-import-not-at-top
      from gnm.shape import gnm_numpy  # pylint: disable=g-import-not-at-top
      from gnm.shape import gnm_shape_specs  # pylint: disable=g-import-not-at-top
      from gnm.shape import semantic_sampler  # pylint: disable=g-import-not-at-top
      from gnm.shape.conversion.openxr import openxr_conversion  # pylint: disable=g-import-not-at-top

      self._gnm_specs = gnm_specs
      self._gnm_numpy = gnm_numpy
      self._gnm_shape_specs = gnm_shape_specs
      self._semantic_sampler = semantic_sampler
      self._openxr_conversion = openxr_conversion
      self._expression_enum = semantic_sampler.Expression
      self.available = True

      if load_models:
        self.load()
    except ImportError as exc:
      logger.info('GNM runtime not available (running in avatar-only mode): %s', exc)

  def load(self) -> None:
    """Downloads/caches and initializes GNM v4 Head and samplers."""
    if not self.available:
      raise RuntimeError('gnm package is not installed in this Python environment.')

    self._gnm_head = self._gnm_numpy.GNM.from_remote(
        version=self._gnm_specs.GNMMajorVersion.V4,
        variant=self._gnm_shape_specs.GNMShapeVariant.HEAD,
    )
    self._expr_sampler = self._semantic_sampler.ExpressionSampler()
    self._openxr_converter = self._openxr_conversion.OpenXRConversion.from_remote(
        self._gnm_specs.GNMMajorVersion.V4
    )
    logger.info('Loaded GNM v4 Head model (%d vertices).', len(self._gnm_head.template_vertex_positions))

  def sample_emotion_pca(self, emotion: str, intensity: float = 0.8) -> np.ndarray | None:
    """Samples a GNM PCA expression vector for the given emotion label."""
    if not self.available or self._expr_sampler is None:
      return None

    import numpy as np  # pylint: disable=g-import-not-at-top

    enum_name = _EMOTION_TO_GNM_NAME.get(emotion.lower().strip())
    if enum_name is None:
      return np.zeros(self._gnm_head.expression_dim, dtype=np.float32)

    expr_cls = getattr(self._expression_enum, enum_name)
    vec = self._expr_sampler.sample_expression(expr_cls, num_samples=1)[0]
    return (vec * float(intensity)).astype(np.float32)

  def openxr_to_pca(self, openxr_68: np.ndarray) -> np.ndarray | None:
    """Converts a 68-dim OpenXR blendshape vector to GNM Head PCA parameters."""
    if not self.available or self._openxr_converter is None:
      return None
    return self._openxr_converter.openxr_to_pca(openxr_68)

  def evaluate_head_vertices(
      self,
      *,
      identity: np.ndarray | None = None,
      expression: np.ndarray | None = None,
      rotations: np.ndarray | None = None,
      translation: np.ndarray | None = None,
  ) -> np.ndarray | None:
    """Evaluates 3D GNM Head vertex positions from model parameters."""
    if not self.available or self._gnm_head is None:
      return None
    return self._gnm_head(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )

  def status(self) -> dict[str, Any]:
    return {
        'gnm_installed': self.available,
        'models_loaded': self._gnm_head is not None,
    }
