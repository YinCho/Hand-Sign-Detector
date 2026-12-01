"""
Run the trained MLP using ONLY numpy, so the Jetson doesn't need a
matching scikit-learn.

Why: a scikit-learn model saved with pickle/joblib only loads in (almost)
the same scikit-learn version it was trained with. The Jetson's apt
scikit-learn is 0.23 (2020); a training laptop has 1.x. Instead we save
the raw weights and do the math ourselves: an MLP is a few matrix
multiplications.

MLP = multilayer perceptron, a small neural network. Here it has layers of
42 -> 128 -> 64 -> 5 numbers: the 42 hand features go in, and one score per
pose comes out. Each layer is "multiply by a weight table (W), add a bias (b),
then apply an activation".

Training side (has scikit-learn):
    from src.inference.classifier import export_mlp
    export_mlp(clf, "checkpoints/gesture_model.npz")                 # MLPClassifier
    export_mlp(clf, "checkpoints/gesture_model.npz", scaler=scaler)  # + StandardScaler
    export_mlp(pipeline, "checkpoints/gesture_model.npz")            # Pipeline(scaler, mlp)

Live side (numpy only):
    model = GestureModel("checkpoints/gesture_model.npz")
    label, confidence = model.predict(features)    # features from normalize()
"""
import json

import numpy as np

from src.inference.hand_landmarks import FEATURE_VERSION, NUM_FEATURES

# Activation = the small function applied after each layer, so the network can
# learn more than straight lines. The model file stores which one was used by
# name, and this table looks up the matching numpy version.
# lambda x: ... is a one-line function.
_ACTIVATIONS = {
    "relu": lambda x: np.maximum(x, 0),             # negatives become 0 (the one our model uses)
    "tanh": np.tanh,                                # squashes to -1..1
    "logistic": lambda x: 1 / (1 + np.exp(-x)),     # squashes to 0..1
    "identity": lambda x: x,                        # does nothing
}


def export_mlp(clf, path, scaler=None):
    """Save a trained scikit-learn model as plain numpy arrays in a .npz file.

    Run on the laptop after training (scripts/train.py does this). Accepts an
    MLPClassifier, optionally with the StandardScaler used before it, or a
    Pipeline(StandardScaler, MLPClassifier).
    """
    # A Pipeline has .steps = [("name", step), ...]. Split it into the scaler and the MLP.
    if hasattr(clf, "steps"):  # sklearn Pipeline
        steps = [s for _, s in clf.steps]   # keep the steps, drop their names
        clf = steps[-1]                     # the last step is the MLP
        # A fitted StandardScaler has .mean_, which is how we recognise it.
        scalers = [s for s in steps[:-1] if hasattr(s, "mean_")]
        if len(steps) > 2 or (len(steps) == 2 and not scalers):
            raise ValueError("Only Pipeline(StandardScaler, MLPClassifier) is supported")
        scaler = scalers[0] if scalers else None
    # coefs_[0] is the first weight table; its row count is how many inputs the model takes.
    if clf.coefs_[0].shape[0] != NUM_FEATURES:
        raise ValueError(f"Model expects {clf.coefs_[0].shape[0]} inputs, features have {NUM_FEATURES}")
    # Store each layer's weights and biases as W0, b0, W1, b1, ...
    # zip pairs them up; enumerate adds the layer number i.
    arrays = {}
    for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        arrays[f"W{i}"], arrays[f"b{i}"] = W, b
    if scaler is not None:
        # The scaler's average and spread for each feature, learned from the training data.
        arrays["scaler_mean"] = scaler.mean_
        arrays["scaler_scale"] = scaler.scale_
    # Settings needed to rebuild the model later, saved as JSON text inside the file.
    meta = {
        "activation": clf.activation,           # e.g. "relu"
        "out_activation": clf.out_activation_,  # "softmax" for 3+ poses, "logistic" for 2
        "classes": [str(c) for c in clf.classes_],  # pose names, in output order
        "n_layers": len(clf.coefs_),
        "feature_version": FEATURE_VERSION,     # so a mismatched model refuses to load
    }
    # np.savez puts several named arrays in one .npz file. **arrays passes the
    # dictionary as W0=..., b0=..., etc.
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    print(f"Exported {meta['n_layers']}-layer MLP, classes {meta['classes']} -> {path}")


class GestureModel:
    """Loads the saved .npz model and guesses the pose from 42 hand features.

    This is what runs on the car. It only needs numpy, not scikit-learn.
    """

    def __init__(self, path):
        # allow_pickle=False: only plain arrays are loaded, never Python objects (safer).
        d = np.load(path, allow_pickle=False)
        # .item() pulls the JSON text out of its array; json.loads turns it back into a dict.
        meta = json.loads(d["meta"].item())
        # Refuse a model made with a different normalize(); it would give wrong answers silently.
        if meta["feature_version"] != FEATURE_VERSION:
            raise ValueError(
                f"Model was trained on features '{meta['feature_version']}', but this code "
                f"makes '{FEATURE_VERSION}'. Retrain or use the matching hand_landmarks.py.")
        self.classes = meta["classes"]
        self._act = _ACTIVATIONS[meta["activation"]]
        self._out = meta["out_activation"]
        # List of (weights, biases), one pair per layer, in order.
        self._layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(meta["n_layers"])]
        self._scaler = (d["scaler_mean"], d["scaler_scale"]) if "scaler_mean" in d else None

    def predict_proba(self, features):
        """Probability for each class, in the order of self.classes (they add up to 1)."""
        # reshape(1, -1) makes it one row of 42 numbers (-1 = "work out the length").
        x = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if self._scaler is not None:
            # Reuse the training means and scales so a live hand has the same feature units.
            x = (x - self._scaler[0]) / self._scaler[1]
        # Each hidden layer mixes the previous values with its weights, adds biases and applies the activation.
        # @ is matrix multiplication. [:-1] = every layer except the last.
        for W, b in self._layers[:-1]:
            x = self._act(x @ W + b)
        # The last layer gives one raw score per pose (no activation yet).
        W, b = self._layers[-1]
        z = (x @ W + b)[0]
        if self._out == "softmax":
            # Softmax turns the scores into probabilities that add up to 1:
            # e^score / sum of all e^scores. A higher score = a higher probability.
            # Subtracting the largest score keeps exp finite without changing probabilities.
            e = np.exp(z - z.max())
            return e / e.sum()
        p = 1 / (1 + np.exp(-z[0]))  # 2 classes: sklearn uses a single logistic output
        return np.array([1 - p, p])

    def predict(self, features):
        """(label, confidence) of the most likely class, e.g. ("palm", 0.97)."""
        p = self.predict_proba(features)
        # The saved class list uses the same order as the output probabilities.
        # argmax = the position of the biggest probability.
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])
