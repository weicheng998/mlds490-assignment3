"""Shared pieces: CUDA enforcement, determinism, the 2-layer MLP, flat-parameter helpers, evaluation."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
NUM_CLASSES = 62
IN_DIM = 28 * 28
HIDDEN = 128


# ---------------------------------------------------------------- device ----
def get_device(allow_cpu=False):
    """CUDA is required. `allow_cpu` exists only for local smoke tests."""
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            raise RuntimeError(f"{torch.cuda.device_count()} GPUs visible. Set CUDA_VISIBLE_DEVICES to ONE card.")
        return torch.device("cuda:0")
    if allow_cpu:
        print("[warn] CUDA unavailable; running on CPU because --allow-cpu was given (smoke test only).")
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available. Training/evaluation requires a GPU "
                       "(use --allow-cpu only for local smoke tests).")


def set_deterministic():
    """Bit-reproducible GPU kernels (needed for the Ray == sequential test)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def sub_seed(*parts):
    """Deterministic 63-bit seed from a tuple of ints (independent streams per (seed, round, client))."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(2, dtype=np.uint64)[0] >> 1)


# ----------------------------------------------------------------- model ----
class MLP(nn.Module):
    """784 -> 128 -> 62 with ReLU ("2-layer fully connected network with 128 hidden units").

    Input is the image in the handout's orientation (background 1.0, ink ~0), possibly perturbed (X' = X + noise).
    The first operation inverts it, 1 - x, so the background is 0. For an MLP this is an affine
    re-parametrisation of the first layer (same function class); it only changes optimisation.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, NUM_CLASSES)

    def forward(self, x):
        h = (1.0 - x).reshape(x.shape[0], IN_DIM)
        return self.fc2(F.relu(self.fc1(h)))


def n_params():
    return IN_DIM * HIDDEN + HIDDEN + HIDDEN * NUM_CLASSES + NUM_CLASSES


def init_weights(seed, device, dtype=torch.float32):
    torch.manual_seed(seed)
    m = MLP()
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().to(device=device, dtype=dtype)


def make_model(device, dtype=torch.float32):
    return MLP().to(device=device, dtype=dtype)


def load_flat(model, w):
    torch.nn.utils.vector_to_parameters(w, model.parameters())


@torch.no_grad()
def evaluate(model, w, X, y, bs=8192):
    """Mean cross-entropy and accuracy of the model with flat weights w on (X, y)."""
    load_flat(model, w)
    tot_loss, correct = 0.0, 0
    for i in range(0, len(y), bs):
        out = model(X[i:i + bs])
        tot_loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    n = max(len(y), 1)
    return tot_loss / n, correct / n


@torch.no_grad()
def predict(model, w, X, bs=8192):
    load_flat(model, w)
    return torch.cat([model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)])


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)
