"""
Frame -> stable hand-sign command. This is the file the robot code uses.

    pipeline = GesturePipeline()            # loads checkpoints/gesture_model.npz if present
    result = pipeline.process(frame_bgr)    # every camera frame
    result.command                          # e.g. "palm", or None = no command

What happens to each frame:
    HandTracker (find 21 joints) -> normalize (42 numbers) -> model (guess a pose
    + how sure) -> CommandSmoother (only pass it on if it's sure and held steady)

Safety rules from the proposal (section 1, "Hand signs"):
  - only act on predictions with confidence >= conf_threshold
  - the same gesture must hold for hold_frames frames in a row
  - losing the hand, or "no_gesture", means NO command (car stops / holds)
"""
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.inference.hand_landmarks import HandTracker, normalize

# os.path.join builds the path with the right slash for Windows or Linux.
DEFAULT_MODEL_PATH = os.path.join("checkpoints", "gesture_model.npz")
CONF_THRESHOLD = 0.8  # the model must be at least 80% sure
HOLD_FRAMES = 5       # ...for 5 frames in a row before it becomes a command


class FingerCountPlaceholder:
    """A fake model for testing before Jerry's trained model existed.

    It just counts straight fingers: 0 = fist, 4 = palm, anything else =
    no_gesture. It has the same predict() as classifier.GestureModel, so the
    rest of the code doesn't care which one it's using.
    """

    classes = ["fist", "palm", "no_gesture"]
    # (fingertip, middle joint) for index, middle, ring and pinky. The thumb is skipped.
    _FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]

    def predict(self, features):
        """Return (pose name, confidence) for one hand."""
        # Back to one [x, y] row per joint. The wrist is already at (0, 0) after normalize().
        p = np.asarray(features).reshape(21, 2)
        # A finger is straight if its tip is clearly farther from the wrist than its
        # middle joint (10% farther). When curled, the tip folds back toward the wrist.
        # sum() of True/False values counts the Trues.
        extended = sum(np.linalg.norm(p[tip]) > 1.1 * np.linalg.norm(p[mid])
                       for tip, mid in self._FINGERS)
        if extended == 0:
            return "fist", 0.9
        if extended == 4:
            return "palm", 0.9
        # 0.6 is below CONF_THRESHOLD, so this never becomes a command.
        return "no_gesture", 0.6


class CommandSmoother:
    """Turns noisy per-frame guesses into a stable command.

    The model guesses on every frame, and a single frame can be wrong (blur,
    hand half turned). This only lets a pose through after the model has said
    the same thing, confidently, for hold_frames frames in a row.
    """

    def __init__(self, threshold=CONF_THRESHOLD, hold_frames=HOLD_FRAMES):
        # a, b = 1, 2 sets two variables in one line.
        self.threshold, self.hold_frames = threshold, hold_frames
        # candidate = the pose we're currently counting; count = frames in a row so far.
        self.candidate, self.count = None, 0

    def update(self, label, confidence):
        """Feed in one frame's guess. Call once per frame.

        label=None means no hand. Returns the command (e.g. "palm"),
        or None for 'no command'.
        """
        # Break the streak when tracking is lost, the hand is neutral or confidence is too low.
        if label is None or confidence < self.threshold or label == "no_gesture":
            self.candidate, self.count = None, 0
            return None
        # Only consecutive predictions of the same pose count toward the five-frame default.
        if label == self.candidate:
            self.count += 1
        else:
            # A different pose: start counting again from 1 for the new one.
            self.candidate, self.count = label, 1
        # A held gesture keeps returning its label until confidence or pose changes.
        # (x if condition else y) is a one-line if/else.
        return label if self.count >= self.hold_frames else None


def load_model(path=DEFAULT_MODEL_PATH):
    """Load Jerry's trained model if the file exists, otherwise the finger-count placeholder.

    Returns (model, name), where name is printed so you can see which one is running.
    """
    if os.path.exists(path):
        # Imported here, not at the top, so the placeholder works even without classifier.py.
        from src.inference.classifier import GestureModel
        return GestureModel(path), "trained model"
    return FingerCountPlaceholder(), "placeholder"


# @dataclass writes the boring __init__ for us: GestureResult(landmarks, label,
# confidence, command) just stores the four values. Optional[X] means "X or None".
@dataclass
class GestureResult:
    """Everything process() found out about one frame."""
    landmarks: Optional[np.ndarray]  # (21, 2) pixels, or None if no hand
    label: Optional[str]             # this frame's raw prediction
    confidence: float                # how sure the model is about label (0 to 1)
    command: Optional[str]           # smoothed command; None = do nothing


class GesturePipeline:
    """The whole hand-sign system in one object: camera frame in, command out.

    Make ONE and reuse it for every frame. The tracker and the smoother remember
    the previous frames, so a new pipeline per frame would never reach a command.
    """

    def __init__(self, model_path=DEFAULT_MODEL_PATH,
                 conf_threshold=CONF_THRESHOLD, hold_frames=HOLD_FRAMES):
        self.model, self.model_name = load_model(model_path)
        self.tracker = HandTracker()
        self.smoother = CommandSmoother(conf_threshold, hold_frames)

    def process(self, frame_bgr):
        """Run one camera frame (an OpenCV BGR image) through every step."""
        # 1. Find the 21 joints (None if there's no hand).
        pts = self.tracker.landmarks(frame_bgr)
        # 2. Turn them into the 42 numbers the model reads.
        features = normalize(pts) if pts is not None else None
        # 3. Ask the model which pose it is and how sure it is.
        if features is None:
            label, conf = None, 0.0
        else:
            label, conf = self.model.predict(features)
        # 4. Only pass on a command once it's been held steadily (CommandSmoother).
        # Expose the raw guess for debugging and the filtered command for the controller.
        return GestureResult(pts, label, conf, self.smoother.update(label, conf))
