"""
Shared hand-landmark code for RoboPet hand signs.

What this file does, start to finish:
    camera frame --HandTracker.landmarks()--> 21 (x, y) joint positions in pixels
                 --normalize()--------------> 42 numbers the classifier reads

Used by BOTH the training side (scripts/collect_data.py, scripts/extract_hagrid.py,
scripts/train.py) and the live side (scripts/live_demo.py, the ROS node on the car).
The classifier only works if training data and live data go through the EXACT
same steps. If you change normalize() or the CSV format, bump FEATURE_VERSION
and tell each other: old models will then refuse to load instead of silently
giving wrong answers.

Landmark order (MediaPipe): 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle,
13-16 ring, 17-20 pinky (each finger: base -> tip).
"""
import time

import cv2
import mediapipe as mp
import numpy as np

# Saved inside every trained model (.npz). classifier.GestureModel compares it
# with this value and refuses to load a model made with different features.
FEATURE_VERSION = "v1-xy-pixels-wrist-maxdist"
NUM_LANDMARKS = 21                # MediaPipe always returns 21 joints per hand
NUM_FEATURES = NUM_LANDMARKS * 2  # x and y for each joint = 42 classifier inputs

# ---- Dataset CSV format (shared by collect_data.py and extract_hagrid.py) ----
# The column names at the top of every CSV. One row per frame:
#   label, timestamp, source  -> what pose it is, when, and where it came from
#   f0 .. f41                 -> the normalized features the model trains on
#   px0, py0 .. px20, py20    -> the original pixel positions, kept so we can
#                                try a different normalize() later without
#                                recording all the data again
# The [... for i in range(...)] lines are list comprehensions: a short way to
# build a list. FEATURE_COLS becomes ["f0", "f1", ..., "f41"].
FEATURE_COLS = [f"f{i}" for i in range(NUM_FEATURES)]
# Two loops in one: for each joint i, add "px<i>" then "py<i>" -> ["px0", "py0", "px1", ...]
RAW_COLS = [f"p{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y")]
HEADER = ["label", "timestamp", "source"] + FEATURE_COLS + RAW_COLS


class HandTracker:
    """Finds one hand in a picture and returns where its 21 joints are.

    It's a thin wrapper around MediaPipe Hands, which works in two steps:
      1. a palm detector looks at a shrunk copy of the whole picture (~192 px)
         to find where a hand is. Small, far-away hands get lost here.
      2. a landmark model zooms in on that hand and places the 21 joints.
    In video mode, step 1 is skipped while the hand is still being tracked
    from the previous frame, which is faster.

    static_image_mode=False: for video (faster, tracks between frames).
    static_image_mode=True:  for unrelated photos, e.g. the HaGRID dataset,
                             where each picture is a different hand.
    """

    def __init__(self, static_image_mode=False, min_detection_confidence=0.6):
        """Set up MediaPipe once. Make one HandTracker and reuse it for every frame."""
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            # Only the person giving the command matters, and one hand is faster.
            max_num_hands=1,
            # How sure the palm detector (step 1) must be before it counts as a hand
            # (0 to 1). Lower = finds smaller/farther hands, but also more false hands.
            min_detection_confidence=min_detection_confidence,
            # If tracking gets less sure than this, MediaPipe runs the palm detector again.
            min_tracking_confidence=0.5,
        )

    def landmarks(self, frame_bgr):
        """Find the hand in one camera frame.

        Returns a (21, 2) array: 21 rows (one per joint), each [x, y] in PIXELS.
        Returns None if no hand was found.

        Pixels (not MediaPipe's 0..1) so the hand's shape isn't stretched by
        the image's aspect ratio: HaGRID photos and the car camera have
        different shapes, and pixels make them comparable.
        """
        # OpenCV stores colours as Blue-Green-Red. MediaPipe expects Red-Green-Blue,
        # so swap the order first or it sees the wrong colours.
        res = self._hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return None  # no hand in this frame
        # .shape of an image is (height, width, colour channels); [:2] keeps the first two.
        h, w = frame_bgr.shape[:2]
        # [0] = the first (and, with max_num_hands=1, only) hand found.
        lm = res.multi_hand_landmarks[0].landmark
        # MediaPipe gives x as a fraction of the width and y as a fraction of the
        # height (0 to 1). Multiply to get pixels. The z (a depth guess) is ignored.
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

    def close(self):
        """Free MediaPipe's memory when the program ends."""
        self._hands.close()


def normalize(pts):
    """Turn the 21 pixel joints into the 42 numbers the classifier reads.

    It removes WHERE the hand is and HOW BIG it looks, so a hand at the edge
    of the picture 3 m away gives about the same numbers as the same pose in
    the middle 1 m away. Only the hand's shape (and which way it points) is left.

    Rotation is NOT removed on purpose: "point down" and "point sideways" are
    the same hand shape, only turned, so the direction has to stay.

    Returns None if the hand is unusable (all points on top of each other).
    """
    # Make sure it's a numpy array, so the maths below works on all joints at once.
    pts = np.asarray(pts, dtype=np.float32)
    # Point 0 is the wrist. Subtracting pts[0] from every row moves the wrist
    # to (0, 0), so the hand's position in the picture no longer matters.
    pts = pts - pts[0]
    # np.linalg.norm(..., axis=1) = the distance of each joint from the wrist
    # (one number per row). The biggest of those is used as the "hand size".
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale < 1e-6:
        return None  # all joints in one spot: bad detection, and dividing by ~0 breaks
    # Divide by the hand size so near (big) and far (small) hands look the same.
    # .flatten() turns [[x0, y0], [x1, y1], ...] into [x0, y0, x1, y1, ...] (42 numbers).
    return (pts / scale).flatten()


def mirror_features(features):
    """Turn a right hand into a left hand (and the other way round).

    Used only while training: every recorded example is also added flipped,
    so the model works with either hand even if we mostly recorded one.
    """
    # .reshape(21, 2) undoes .flatten(): back to one [x, y] row per joint.
    # .copy() so the original features aren't changed.
    f = np.asarray(features, dtype=np.float32).reshape(NUM_LANDMARKS, 2).copy()
    # f[:, 0] means "column 0 of every row" = every x. Making x negative flips
    # the hand left-right around the wrist. y stays the same, so a downward
    # point is still a downward point.
    f[:, 0] *= -1
    return f.flatten()


def make_row(label, pts, source):
    """Build one CSV row for the training data, or None if the hand is unusable.

    label:  the pose name, e.g. "palm"
    pts:    (21, 2) pixel joints from HandTracker.landmarks()
    source: where it came from, e.g. "laptop" or "hagrid"
    """
    features = normalize(pts)
    if features is None:
        return None
    # Same column order as HEADER: label, timestamp, source, f0..f41, raw pixels.
    # f"{v:.5f}" writes a number with 5 decimals as text; pixels only need 1 decimal.
    # time.time() = seconds since 1970, used as the timestamp.
    return ([label, f"{time.time():.3f}", source]
            + [f"{v:.5f}" for v in features]
            + [f"{v:.1f}" for v in np.asarray(pts).flatten()])


# ---- Display helpers (not needed for training) ----
# Which joints to join with a line when drawing, as pairs of joint numbers,
# e.g. (0, 1) = wrist to thumb base. MediaPipe provides this list.
CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)


def mirror_for_display(frame):
    """Flip the picture left-right so the screen acts like a mirror.

    Only for what you SEE. Always detect on the un-flipped frame so the data
    matches the car camera, which is not mirrored.
    """
    return cv2.flip(frame, 1)  # 1 = flip left-right (0 would flip upside down)


def draw(frame, pts, mirrored=True):
    """Draw the hand's joints and bones on the picture (changes `frame` in place).

    mirrored=True if the frame went through mirror_for_display().
    """
    w = frame.shape[1]  # picture width in pixels
    # The joints were found on the un-flipped frame. If the picture on screen is
    # flipped, flip each x too (x -> w - 1 - x) so the dots land on the hand.
    # OpenCV drawing needs whole numbers, hence int().
    px = [(int(w - 1 - x) if mirrored else int(x), int(y)) for x, y in pts]
    # Colours are (Blue, Green, Red), 0-255. The last number is line thickness.
    for a, b in CONNECTIONS:
        cv2.line(frame, px[a], px[b], (255, 255, 255), 2)   # white bones
    for i, p in enumerate(px):  # enumerate gives the joint number i and its point p
        cv2.circle(frame, p, 5, (0, 200, 0), -1)            # green dot, -1 = filled
        cv2.putText(frame, str(i), (p[0] + 6, p[1] - 6),    # joint number in yellow,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)  # just above-right
