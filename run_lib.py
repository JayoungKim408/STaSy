# coding=utf-8
# pylint: skip-file
"""Training and evaluation for score-based generative models."""
import os
import logging
import random
import collections

import numpy as np
import pandas as pd
import torch
import tensorflow as tf
from torch.utils.data import DataLoader
from torch.utils import tensorboard
from absl import flags

import datasets
import evaluation
import likelihood
import losses
import sampling
import sde_lib
from models import ncsnpp_tabular  # Ensure side-effects/registrations
from models import utils as mutils
from models.ema import ExponentialMovingAverage
from utils import save_checkpoint, restore_checkpoint, apply_activate

FLAGS = flags.FLAGS


def _set_seeds(seed: int):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  tf.random.set_seed(seed)


def _select_metric(meta):
  if meta['problem_type'] == 'binary_classification':
    return 'binary_f1'
  elif meta['problem_type'] == 'regression':
    return 'r2'
  else:
    return 'macro_f1'


def _get_sampling_fn(config, sde, inverse_scaler, sampling_eps, batch_size, dim):
  sampling_shape = (batch_size, dim)
  return sampling.get_sampling_fn(config, sde, sampling_shape, inverse_scaler, sampling_eps)


def _get_metric_from_scores(scores, metric: str):
  """
  Accepts scores as pd.Series, pd.DataFrame, or list[dict]/dict-like.
  Returns float(metric) or np.nan.
  """
  if isinstance(scores, pd.Series):
    val = scores.get(metric, np.nan)
    try:
      return float(val)
    except Exception:
      return np.nan

  if isinstance(scores, pd.DataFrame):
    try:
      return float(scores.select_dtypes(include=[np.number]).mean(axis=0, skipna=True).get(metric, np.nan))
    except Exception:
      return np.nan

  # Fallback for list[dict] etc.
  try:
    df = pd.DataFrame(scores)
    return float(df.select_dtypes(include=[np.number]).mean(axis=0, skipna=True).get(metric, np.nan))
  except Exception:
    return np.nan


def _build_sde(config):
  sde_name = config.training.sde.lower()
  if sde_name == 'vpsde':
    sde = sde_lib.VPSDE(beta_min=config.model.beta_min,
                        beta_max=config.model.beta_max,
                        N=config.model.num_scales)
    eps = 1e-3
  elif sde_name == 'subvpsde':
    sde = sde_lib.subVPSDE(beta_min=config.model.beta_min,
                           beta_max=config.model.beta_max,
                           N=config.model.num_scales)
    eps = 1e-3
  elif sde_name == 'vesde':
    sde = sde_lib.VESDE(sigma_min=config.model.sigma_min,
                        sigma_max=config.model.sigma_max,
                        N=config.model.num_scales)
    eps = 1e-5
  else:
    raise NotImplementedError(f"SDE {config.training.sde} unknown.")
  return sde, eps


def train(config, workdir):
  # ---- seeds / logging / tb ----
  _set_seeds(2021)

  tb_dir = os.path.join(workdir, "tensorboard")
  samples_dir = os.path.join(workdir, "samples")
  os.makedirs(tb_dir, exist_ok=True)
  os.makedirs(samples_dir, exist_ok=True)
  writer = tensorboard.SummaryWriter(tb_dir)

  # ---- model & optim ----
  score_model = mutils.create_model(config)
  num_params = sum(p.numel() for p in score_model.parameters())
  print("the number of parameters", num_params)

  ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
  optimizer = losses.get_optimizer(config, score_model.parameters())
  state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0, epoch=0)

  checkpoint_dir = os.path.join(workdir, "checkpoints")
  checkpoint_meta_path = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
  os.makedirs(checkpoint_dir, exist_ok=True)
  os.makedirs(os.path.dirname(checkpoint_meta_path), exist_ok=True)

  state = restore_checkpoint(checkpoint_meta_path, state, config.device)
  initial_epoch = int(state['epoch'])

  # ---- data ----
  train_ds, eval_ds, (transformer, meta) = datasets.get_dataset(
      config, uniform_dequantization=config.data.uniform_dequantization
  )
  metric = _select_metric(meta)

  logging.info(f"train shape : {train_ds.shape}")
  logging.info(f"eval.shape : {eval_ds.shape}")
  logging.info(f"batch size: {config.training.batch_size}")
  train_ds_inv = transformer.inverse_transform(train_ds)
  if metric != "r2":
    logging.info('raw data : {}'.format(collections.Counter(train_ds_inv[:, -1])))

  train_iter = DataLoader(train_ds, batch_size=config.training.batch_size)
  _ = iter(DataLoader(eval_ds, batch_size=config.eval.batch_size))  # kept for parity

  inverse_scaler = datasets.get_data_inverse_scaler(config)

  # ---- SDE & train step ----
  sde, sampling_eps = _build_sde(config)
  logging.info(score_model)

  optimize_fn = losses.optimization_manager(config)
  train_step_fn = losses.get_step_fn(
      sde, train=True, optimize_fn=optimize_fn,
      reduce_mean=config.training.reduce_mean,
      continuous=config.training.continuous,
      likelihood_weighting=config.training.likelihood_weighting,
      workdir=workdir, spl=config.training.spl, writer=writer,
      alpha0=config.model.alpha0, beta0=config.model.beta0
  )

  if config.training.snapshot_sampling:
    # define function that will be reused (but we still pass shape at call)
    sampling_fn = sampling.get_sampling_fn

  logging.info("Starting training loop at epoch %d." % (initial_epoch,))
  scores_max = -np.inf

  # Pre-build likelihood fn for logging (optional)
  likelihood_fn = likelihood.get_likelihood_fn(sde, inverse_scaler)

  # train loop
  for epoch in range(initial_epoch, config.training.epoch + 1):
    state['epoch'] += 1
    for iteration, batch in enumerate(train_iter):
      batch = batch.to(config.device).float()
      loss = train_step_fn(state, batch)
      writer.add_scalar("training_loss", float(loss.item()), state['step'])

    logging.info("epoch: %d, iter: %d, training_loss: %.5e", epoch, iteration, loss.item())

    # ---- snapshot sampling & eval scores ----
    EVAL_EVERY = 10
    if epoch == 0 or epoch % EVAL_EVERY == 0:
      ema.store(score_model.parameters())
      ema.copy_to(score_model.parameters())

      # shape = (full train size, dim)
      sampling_shape = (train_ds.shape[0], config.data.image_size)
      sampling_callable = _get_sampling_fn(config, sde, inverse_scaler, sampling_eps,
                                           sampling_shape[0], sampling_shape[1])
      sample, _ = sampling_callable(score_model, sampling_shape=sampling_shape)
      sample = apply_activate(sample, transformer.output_info)
      ema.restore(score_model.parameters())

      # get bpd datasets for eval
      train_ds_bpd, eval_ds_bpd, _ = datasets.get_dataset(
          config, uniform_dequantization=True, evaluation=True
      )

      # invert transforms
      sample_np = transformer.inverse_transform(sample.cpu().numpy())
      eval_samples = transformer.inverse_transform(eval_ds_bpd)
      train_samples = transformer.inverse_transform(train_ds_bpd)

      # compute scores (our evaluation now returns pd.Series means)
      scores, _ = evaluation.compute_scores(
          train=train_samples, test=eval_samples,
          synthesized_data=[sample_np], metadata=meta
      )

      if metric != "r2":
        logging.info('sampling data : {}'.format(collections.Counter(sample_np[:, -1])))

      f1 = _get_metric_from_scores(scores, metric)
      logging.info(f"epoch: {epoch}, {metric}: {f1}")
      writer.add_scalar(metric, float(f1), epoch)

      if f1 > scores_max:
        scores_max = f1
        save_checkpoint(os.path.join(checkpoint_dir, 'checkpoint_max.pth'), state)

      # save rolling meta checkpoint
      save_checkpoint(checkpoint_meta_path, state)

  # ---- final sampling (multi-round) ----
  train_ds_bpd, eval_ds_bpd, _ = datasets.get_dataset(
      config, uniform_dequantization=True, evaluation=True
  )
  ckpt_filename = os.path.join(checkpoint_dir, "checkpoint_max.pth")
  state = restore_checkpoint(ckpt_filename, state, device=config.device)
  logging.info(f"checkpoint : {state['step']}")
  ema.copy_to(score_model.parameters())

  sample_list = []
  num_sampling_rounds = 5
  sampling_shape = (train_ds.shape[0], config.data.image_size)
  sampling_callable = _get_sampling_fn(config, sde, inverse_scaler, sampling_eps,
                                       sampling_shape[0], sampling_shape[1])

  for r in range(num_sampling_rounds):
    samples, _ = sampling_callable(score_model, sampling_shape=sampling_shape)
    samples = apply_activate(samples, transformer.output_info)
    samples = transformer.inverse_transform(samples.cpu().numpy())
    sample_list.append(samples)
    pd.DataFrame(samples).to_csv(os.path.join(samples_dir, f"{r}.csv"), index=False)

  eval_samples = transformer.inverse_transform(eval_ds_bpd)
  train_samples = transformer.inverse_transform(train_ds_bpd)

  scores, _ = evaluation.compute_scores(
      train=train_samples, test=eval_samples,
      synthesized_data=sample_list, metadata=meta
  )
  pd.DataFrame(scores).to_csv(os.path.join(workdir, "results.csv"), index=False)
  logging.info(f"{scores}")


def eval(config, workdir):
  _set_seeds(2022)

  # model
  score_model = mutils.create_model(config)
  print(score_model)
  num_params = sum(p.numel() for p in score_model.parameters())
  print("the number of parameters", num_params)

  ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
  optimizer = losses.get_optimizer(config, score_model.parameters())
  state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0, epoch=0)

  checkpoint_dir = os.path.join(workdir, "checkpoints")
  checkpoint_path = os.path.join(workdir, "checkpoints", "checkpoint_finetune.pth")
  samples_dir = os.path.join(workdir, "samples")
  os.makedirs(checkpoint_dir, exist_ok=True)
  os.makedirs(samples_dir, exist_ok=True)

  state = restore_checkpoint(checkpoint_path, state, config.device)

  train_ds, eval_ds, (transformer, meta) = datasets.get_dataset(
      config, uniform_dequantization=config.data.uniform_dequantization
  )
  metric = _select_metric(meta)

  # bpd/eval sets and SDE
  train_ds_bpd, eval_ds_bpd, _ = datasets.get_dataset(
      config, uniform_dequantization=True, evaluation=True
  )
  logging.info(f"checkpoint : {state['step']}")
  ema.copy_to(score_model.parameters())

  inverse_scaler = datasets.get_data_inverse_scaler(config)
  sde, sampling_eps = _build_sde(config)
  logging.info(score_model)

  sample_list = []
  num_sampling_rounds = 5
  sampling_shape = (train_ds.shape[0], config.data.image_size)
  sampling_callable = _get_sampling_fn(config, sde, inverse_scaler, sampling_eps,
                                       sampling_shape[0], sampling_shape[1])

  for r in range(num_sampling_rounds):
    samples, _ = sampling_callable(score_model, sampling_shape=sampling_shape)
    samples = apply_activate(samples, transformer.output_info)
    samples = transformer.inverse_transform(samples.cpu().numpy())
    sample_list.append(samples)
    pd.DataFrame(samples).to_csv(os.path.join(samples_dir, f"{r}.csv"), index=False)

  eval_samples = transformer.inverse_transform(eval_ds_bpd)
  train_samples = transformer.inverse_transform(train_ds_bpd)
  scores, _ = evaluation.compute_scores(
      train=train_samples, test=eval_samples,
      synthesized_data=sample_list, metadata=meta
  )
  pd.DataFrame(scores).to_csv(os.path.join(workdir, "results.csv"), index=False)
  logging.info(f"{scores}")


def fine_tune(config, workdir):
  _set_seeds(2022)

  tb_dir = os.path.join(workdir, "tensorboard")
  samples_dir = os.path.join(workdir, "samples")
  os.makedirs(tb_dir, exist_ok=True)
  os.makedirs(samples_dir, exist_ok=True)
  writer = tensorboard.SummaryWriter(tb_dir)

  # model/optim
  score_model = mutils.create_model(config)
  num_params = sum(p.numel() for p in score_model.parameters())
  print("the number of parameters", num_params)

  ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
  optimizer = losses.get_optimizer(config, score_model.parameters())
  state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0, epoch=0)

  checkpoint_dir = os.path.join(workdir, "checkpoints")
  checkpoint_meta_path = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
  os.makedirs(checkpoint_dir, exist_ok=True)
  os.makedirs(os.path.dirname(checkpoint_meta_path), exist_ok=True)

  # data
  train_ds, eval_ds, (transformer, meta) = datasets.get_dataset(
      config, uniform_dequantization=config.data.uniform_dequantization
  )
  metric = _select_metric(meta)

  logging.info(f"train shape : {train_ds.shape}")
  logging.info(f"eval.shape : {eval_ds.shape}")

  train_ds_inv = transformer.inverse_transform(train_ds)
  if metric != 'r2':
    logging.info('raw data : {}'.format(collections.Counter(train_ds_inv[:, -1])))

  inverse_scaler = datasets.get_data_inverse_scaler(config)

  # SDE
  sde, sampling_eps = _build_sde(config)
  logging.info(score_model)

  optimize_fn = losses.optimization_manager(config)
  train_step_fn = losses.get_step_fn(
      sde, train=True, optimize_fn=optimize_fn,
      reduce_mean=config.training.reduce_mean,
      continuous=config.training.continuous,
      likelihood_weighting=config.training.likelihood_weighting,
      workdir=workdir, spl=False, writer=writer,
      alpha0=config.model.alpha0, beta0=config.model.beta0
  )

  # restore best pretrain checkpoint for fine-tuning
  ckpt_filename = os.path.join(checkpoint_dir, "checkpoint_max.pth")
  state = restore_checkpoint(ckpt_filename, state, device=config.device)
  logging.info(f"checkpoint : {state['step']}")
  ema.copy_to(score_model.parameters())

  # likelihood-based selection
  likelihood_fn = likelihood.get_likelihood_fn(
      sde, inverse_scaler,
      config.training.hutchinson_type,
      config.training.tolerance,
      config.training.tolerance
  )

  train_ds_t = torch.tensor(train_ds, device=config.device, dtype=torch.float32)
  train_ll = likelihood_fn(score_model, train_ds_t, eps_iters=config.training.eps_iters)[0]

  if config.training.retrain_type == 'median':
    idx = train_ll <= torch.median(train_ll)
  elif config.training.retrain_type == 'mean':
    idx = train_ll <= torch.mean(train_ll)
  else:
    idx = train_ll <= torch.median(train_ll)

  logging.info(f"log likelihood mean: {torch.mean(train_ll)}, median : {torch.median(train_ll)}, std : {torch.std(train_ll)}")
  re_train = train_ds_t[idx]
  logging.info(f"the number of re-train: {len(re_train)} / {len(train_ll)}")

  train_iter = DataLoader(re_train, batch_size=config.training.batch_size)

  # a quick pre-sample (optional)
  sampling_shape = (train_ds.shape[0], config.data.image_size)
  sampling_callable = _get_sampling_fn(config, sde, inverse_scaler, sampling_eps,
                                       sampling_shape[0], sampling_shape[1])

  scores_max = -np.inf
  step = 0

  for epoch in range(config.training.fine_tune_epochs):
    logging.info("----------- epoch %d START ----------", epoch)
    for iteration, batch in enumerate(train_iter):
      batch = batch.to(config.device).float()
      loss = train_step_fn(state, batch)
      logging.info("epoch: %d, iter: %d, training_loss: %.5e", epoch, iteration, loss.item())
      writer.add_scalar("training_loss", float(loss.item()), step)
      step += 1
    logging.info("----------- epoch %d END ----------", epoch)

    # evaluate likelihood deltas
    train_ll_after = likelihood_fn(score_model, train_ds_t, eps_iters=config.training.eps_iters)[0]
    logging.info(
      f"epoch {epoch} log likelihood mean: {torch.mean(train_ll_after)}, "
      f"median : {torch.median(train_ll_after)}, std : {torch.std(train_ll_after)}"
    )

    diff = train_ll_after - train_ll
    idx_after = diff < -0.1
    re_train = train_ds_t[idx_after]
    logging.info(f"the number of decreased likelihood: {len(re_train)} / {len(train_ll)}")
    if len(re_train) > 0:
      train_iter = DataLoader(re_train, batch_size=config.training.batch_size)

    # sampling and compute scores
    logging.info(f"epoch : {epoch} --- sampling")
    train_bpd, eval_bpd, _ = datasets.get_dataset(config, uniform_dequantization=True, evaluation=True)

    sample_list = []
    num_sampling_rounds = 5
    for r in range(num_sampling_rounds):
      samples, _ = sampling_callable(score_model, sampling_shape)
      samples = apply_activate(samples, transformer.output_info)
      samples = transformer.inverse_transform(samples.cpu().numpy())
      sample_list.append(samples)

    eval_samples = transformer.inverse_transform(eval_bpd)
    train_samples = transformer.inverse_transform(train_bpd)

    if metric != 'r2' and len(sample_list) > 0:
      logging.info('sampling data : {}'.format(collections.Counter(sample_list[-1][:, -1])))

    scores, _ = evaluation.compute_scores(
        train=train_samples, test=eval_samples,
        synthesized_data=sample_list, metadata=meta
    )
    f1 = _get_metric_from_scores(scores, metric)
    logging.info(f"epoch {epoch} {metric}: {f1}")

    if f1 > scores_max:
      scores_max = f1
      save_checkpoint(os.path.join(checkpoint_dir, 'checkpoint_finetune.pth'), state)
