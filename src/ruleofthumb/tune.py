"""Automatic hyperparameter tuning for RoT explainers.

Keras-tuner-style search over the exposed training hyperparameters
(``learning_rate``, ``batch_size``, ``epochs``, ``weight_decay``):
candidates are fitted on a seeded train split, scored on held-out data
(by plain agreement unless ``scoring="reveal"`` is named), and the
winner is refit on all data. Dropout is
a fixed method constant (0.5) and is never searched.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import shutil
import tempfile
from typing import Any

import numpy as np
import torch

from ruleofthumb.explain import Explainer, _is_path_batch, _is_string_batch, fit_image, fit_tabular, fit_text

DEFAULT_SPACE = {
    "learning_rate": [0.003, 0.01, 0.03, 0.1],
    "batch_size": [64, 500, 2000],
    "epochs": [100, 300, 600],
    "weight_decay": [0.0, 0.01, 0.05],
}

_FACTORIES = {"tabular": fit_tabular, "text": fit_text, "image": fit_image}


@dataclasses.dataclass(frozen=True)
class AutotuneResult:
    """Outcome of an :func:`autotune` search.

    Attributes:
        explainer: the winning configuration refit on **all** data.
        best_params: hyperparameters of the best validation candidate.
        best_score: held-out score of that candidate under the requested
            ``scoring`` (plain agreement by default, final-step reveal
            accuracy only when ``scoring="reveal"`` was named).
        trials: every candidate as ``{"params": ..., "score": ...}``,
            sorted best-first.
    """

    explainer: Explainer
    best_params: dict
    best_score: float
    trials: list


def _resolve_modality(x_inputs, modality):
    if modality != "auto":
        return modality
    if _is_path_batch(x_inputs):
        return "image"
    if _is_string_batch(x_inputs):
        return "text"
    ndim = np.asarray(x_inputs).ndim
    detected = {2: "tabular", 3: "text", 4: "image"}.get(ndim)
    if detected is None:
        raise ValueError(f"cannot infer a modality from input ndim={ndim}; pass modality= explicitly")
    return detected


def _split(n, validation_split, seed):
    rng = np.random.RandomState(seed)
    permuted = rng.permutation(n)
    n_val = max(1, round(n * validation_split))
    return permuted[n_val:], permuted[:n_val]


def _candidates(space, search, n_candidates, seed):
    keys = sorted(space)
    if search == "grid":
        return [dict(zip(keys, values)) for values in itertools.product(*(space[key] for key in keys))]
    rng = np.random.RandomState(seed)
    seen, combos, attempts = set(), [], 0
    while len(combos) < n_candidates and attempts < n_candidates * 20:
        attempts += 1
        combo = {key: space[key][int(rng.randint(len(space[key])))] for key in keys}
        marker = tuple(sorted(combo.items()))
        if marker not in seen:
            seen.add(marker)
            combos.append(combo)
    return combos


def _subset(inputs, indices):
    if isinstance(inputs, list):
        return [inputs[i] for i in indices]
    return inputs[indices]


def _split_value(value, indices, n):
    """Split a sample-aligned ``autotune`` kwarg alongside ``x`` / ``y``; pass the rest through."""
    if value is None or isinstance(value, (str, dict)):
        return value
    try:
        length = len(value)
    except TypeError:
        return value
    if length != n:
        return value
    return _subset(list(value) if isinstance(value, list) else np.asarray(value), indices)


def _split_kwargs(kwargs, indices, n):
    return {key: _split_value(value, indices, n) for key, value in kwargs.items()}


def _to_disk(arrays, folder):
    """Write each array to ``folder`` as ``.npy`` and reopen it memory-mapped.

    Copy-on-write (``mmap_mode="c"``): the maps are writable, so the factories wrap them without copying,
    and nothing is ever written back to the files.
    """
    out = {}
    for name, array in arrays.items():
        path = os.path.join(folder, f"{name}.npy")
        np.save(path, np.ascontiguousarray(array))
        out[name] = np.load(path, mmap_mode="c")
    return out


def _agreement_score(explainer, x_val, y_val, mask=None):
    """Plain held-out agreement: surrogate predictions vs black-box labels.

    No reveal machinery runs here — this is the default candidate
    scoring, so tuning stays free of interventions unless asked.
    """
    kwargs = {"mask": mask} if mask is not None else {}
    preds = np.asarray(explainer.predict(x_val, **kwargs).cpu())
    return float((preds == np.asarray(y_val).flatten()).mean())


def _reveal_score(explainer, x_val, y_val, mask=None):
    """Final-step reveal accuracy on held-out data.

    Runs the reveal pipeline (`get_order` + `score_ordering`) against
    the surrogate — used only when ``scoring="reveal"`` is named.
    """
    order = explainer.get_order(x_val, mask=mask)
    curve = explainer.score_ordering(x_val, torch.from_numpy(np.asarray(y_val).astype(np.int64)), order)
    return float(curve[-1])


_SCORINGS = {"agreement": _agreement_score, "reveal": _reveal_score}


def autotune(
    y_outputs: Any,
    x_inputs: Any,
    *,
    modality: str = "auto",
    search: str = "random",
    n_candidates: int = 8,
    space: dict[str, list[Any]] | None = None,
    validation_split: float = 0.25,
    seed: int | None = None,
    device: Any | None = None,
    n_classes: int | None = None,
    scoring: str = "agreement",
    cache_dir: str | os.PathLike | bool = True,
    **model_kwargs: Any,
) -> AutotuneResult:
    """Search the training hyperparameters and return the best fitted explainer.

    Candidates are fitted on a seeded train split via the regular
    :func:`fit_tabular` / :func:`fit_text` / :func:`fit_image` factories,
    scored on the held-out split, and the winner is
    refit on **all** data. Each candidate gets its own seed (``seed + i``)
    so comparisons are fair.

    Args:
        y_outputs: black-box outputs; same semantics as the factories.
        x_inputs: arrays or raw strings / file paths (native ingestion is
            supported; padding masks are derived automatically).
        modality: ``"auto"`` detects from the input, like :func:`ruleofthumb.fit`.
        search: ``"random"`` samples ``n_candidates`` unique combinations;
            ``"grid"`` enumerates every combination in ``space``.
        n_candidates: number of random-search candidates.
        space: hyperparameter search space; defaults to
            :data:`DEFAULT_SPACE`. Keys must be a subset of it.
        validation_split: fraction of samples held out for scoring.
        scoring: ``"agreement"`` (default) scores candidates by plain
            held-out surrogate-vs-label agreement, running no reveal
            machinery; ``"reveal"`` scores by final-step reveal accuracy
            (the surrogate's predicted-class accuracy at full reveal)
            instead. Reveal-based scoring runs only when named here.
        seed: controls the split, candidate sampling and candidate fits.
        cache_dir: where the search keeps its train / validation arrays.
            ``True`` (default) writes them to a temporary folder and reads
            them back memory-mapped, deleting the folder when the search
            ends; a path writes them there and keeps the files; ``False``
            keeps everything in memory. Raw strings always stay in memory.
        device: forwarded to the factories.
        n_classes: forwarded to the factories; inferred from
            ``len(unique(y_outputs))`` when omitted.
        **model_kwargs: forwarded to the factories for both the candidate
            fits and the final refit (e.g. ``nonlinear``, ``l1_penalty``,
            ``mask``). Sample-aligned array values (a
            ``mask`` with one entry per sample) are split alongside ``x`` /
            ``y``; scalars, strings and dicts pass through whole.

    Returns:
        :class:`AutotuneResult` with the full-data refit in ``.explainer``.
    """
    if search not in ("random", "grid"):
        raise ValueError(f"unknown search strategy: {search!r}")
    if scoring not in _SCORINGS:
        raise ValueError(f"unknown scoring: {scoring!r}; expected one of {sorted(_SCORINGS)}")
    if not 0 < validation_split < 1:
        raise ValueError("validation_split must be in (0, 1)")
    space = DEFAULT_SPACE if space is None else space
    unknown = set(space) - set(DEFAULT_SPACE)
    if unknown:
        raise ValueError(f"unknown hyperparameters in space: {sorted(unknown)}")

    modality = _resolve_modality(x_inputs, modality)
    factory = _FACTORIES[modality]
    inputs = list(x_inputs) if _is_string_batch(x_inputs) else np.asarray(x_inputs)
    labels = np.asarray(y_outputs).flatten()
    if n_classes is None:
        n_classes = len(np.unique(labels))

    train_idx, val_idx = _split(len(inputs), validation_split, seed)
    y_train, y_val = labels[train_idx], labels[val_idx]
    folder = None
    if cache_dir is False or isinstance(inputs, list):
        x_train, x_val = _subset(inputs, train_idx), _subset(inputs, val_idx)
    else:  # the search reads its data from disk, not RAM
        folder = tempfile.mkdtemp(prefix="rot_autotune_") if cache_dir is True else os.fspath(cache_dir)
        os.makedirs(folder, exist_ok=True)
        stored = _to_disk({"x_train": inputs[train_idx], "x_val": inputs[val_idx]}, folder)
        x_train, x_val = stored["x_train"], stored["x_val"]
    train_kwargs = _split_kwargs(model_kwargs, train_idx, len(inputs))
    val_mask = _split_value(model_kwargs.get("mask"), val_idx, len(inputs))

    trials = []
    try:
        for i, params in enumerate(_candidates(space, search, n_candidates, seed)):
            candidate_seed = None if seed is None else seed + i
            candidate = factory(
                y_train, x_train, seed=candidate_seed, device=device, n_classes=n_classes, **train_kwargs, **params
            )
            score = _SCORINGS[scoring](candidate, x_val, y_val, mask=val_mask)
            trials.append({"params": params, "score": score})
    finally:
        if cache_dir is True and folder is not None:  # ponytail: on Windows still-mapped files can outlive this
            shutil.rmtree(folder, ignore_errors=True)
    trials.sort(key=lambda trial: trial["score"], reverse=True)

    best = trials[0]
    explainer = factory(y_outputs, x_inputs, seed=seed, device=device, n_classes=n_classes, **model_kwargs, **best["params"])
    return AutotuneResult(explainer=explainer, best_params=best["params"], best_score=best["score"], trials=trials)
