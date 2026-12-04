from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import infer_gripper_plug_single as gripper


@pytest.mark.parametrize(('state', 'status'), [
    ('stable_grasp', 'ok'), ('unstable_grasp', 'failed'),
    ('no_plug', 'failed'), ('no_detection', 'failed'),
])
def test_frame_status_preserves_grasp_state(monkeypatch, state, status):
    detection = None if state == 'no_detection' else {'class_name': state}
    monkeypatch.setattr(gripper, 'choose_detection', lambda _: detection)
    args = SimpleNamespace(imgsz=640, conf=0.25, iou=0.7, device='cpu', max_det=10)
    model = Mock()
    model.predict.return_value = [object()]
    result, _ = gripper.predict_frame(np.zeros((32, 32, 3), np.uint8), model, args)
    assert (result['status'], result['grasp_state']) == (status, state)
