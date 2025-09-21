# utils.py

import os
import logging
import torch
import tensorflow as tf
import torch.nn.functional as F

def _safe_torch_load(ckpt_path, device):
    """
    Tries to load a checkpoint robustly across PyTorch versions:
    1) First, force legacy behavior (weights_only=False).
    2) If that fails (e.g., due to safe unpickling), allow-list numpy scalar
       and try weights_only=True.
    """
    # 1) Legacy behavior that works with older pickles (WARNING: only for trusted files)
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except Exception as primary_err:
        # 2) Safe fallback: allow-list numpy scalar, then try weights_only=True
        try:
            from torch.serialization import add_safe_globals  # PyTorch 2.6+
            import numpy as _np
            add_safe_globals([_np.core.multiarray.scalar])
        except Exception:
            # If add_safe_globals isn't available, just proceed to try weights_only=True
            pass

        try:
            return torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception as fallback_err:
            logging.error(
                "Failed to load checkpoint %s.\nPrimary error: %s\nFallback error: %s",
                ckpt_path, primary_err, fallback_err
            )
            raise  # Let caller decide how to proceed


def restore_checkpoint(ckpt_dir, state, device):
    """
    Restores optimizer, model, ema, step, epoch from a checkpoint file.
    If the checkpoint does not exist, returns the input state unchanged
    and ensures the directory exists.
    """
    if not tf.io.gfile.exists(ckpt_dir):
        # Ensure the directory exists for future saves
        tf.io.gfile.makedirs(os.path.dirname(ckpt_dir))
        logging.warning(
            "No checkpoint found at %s. Returned the same state as input", ckpt_dir
        )
        return state

    # Load (robust to PyTorch 2.6 changes)
    loaded_state = _safe_torch_load(ckpt_dir, device=device)

    # Merge safely (handle possibly-missing keys)
    if "optimizer" in loaded_state and state.get("optimizer") is not None:
        try:
            state["optimizer"].load_state_dict(loaded_state["optimizer"])
        except Exception as e:
            logging.warning("Could not load optimizer state: %s", e)

    if "model" in loaded_state and state.get("model") is not None:
        try:
            state["model"].load_state_dict(loaded_state["model"], strict=False)
        except Exception as e:
            logging.warning("Could not load model state: %s", e)

    if "ema" in loaded_state and state.get("ema") is not None:
        try:
            state["ema"].load_state_dict(loaded_state["ema"])
        except Exception as e:
            logging.warning("Could not load EMA state: %s", e)

    # Scalars
    if "step" in loaded_state:
        state["step"] = loaded_state["step"]
    if "epoch" in loaded_state:
        state["epoch"] = loaded_state["epoch"]

    return state


def save_checkpoint(ckpt_dir, state):
    """
    Saves the minimal state needed to resume training/eval.
    """
    saved_state = {
        "optimizer": state["optimizer"].state_dict() if state.get("optimizer") else None,
        "model": state["model"].state_dict() if state.get("model") else None,
        "ema": state["ema"].state_dict() if state.get("ema") else None,
        "step": state.get("step", 0),
        "epoch": state.get("epoch", 0),
    }
    # Ensure the directory exists
    ckpt_parent = os.path.dirname(ckpt_dir)
    if ckpt_parent and not tf.io.gfile.exists(ckpt_parent):
        tf.io.gfile.makedirs(ckpt_parent)
    torch.save(saved_state, ckpt_dir)


def apply_activate(data, output_info):
    """
    Applies activation per column block based on output_info.
    Explicitly sets dim for softmax to avoid deprecation warnings.
    """
    data_t = []
    st = 0
    for item in output_info:
        width, act = item[0], item[1]
        ed = st + width

        if act == "tanh":
            data_t.append(torch.tanh(data[:, st:ed]))
        elif act == "sigmoid":
            # Data is assumed to already be in [0,1] after inverse scaler,
            # but we keep identity here to match the original behavior.
            data_t.append(data[:, st:ed])
        elif act == "softmax":
            # Explicit dim so PyTorch doesn't warn about implicit dimension choice.
            # After slicing, shape is [batch, width], so dim=1 is the class dimension.
            data_t.append(F.softmax(data[:, st:ed], dim=1))
        else:
            raise AssertionError(f"Unknown activation type: {act}")

        st = ed

    return torch.cat(data_t, dim=1)
