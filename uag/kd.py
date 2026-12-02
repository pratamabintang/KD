"""Online multi-level knowledge distillation (encoder FitNets + output binary DIST)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from uag.losses import dice_loss, dist_loss_binary, feature_kd_loss, get_loss
from uag.metrics import get_metrics
from uag.models.attention_unet import ENCODER_FEATURE_LAYERS, KINIT


def _build_feature_probe(model: keras.Model, layer_names: Sequence[str]) -> keras.Model:
    """Create a multi-output probe returning stage activations followed by model output."""
    outputs = [model.get_layer(name).output for name in layer_names] + [model.output]
    return keras.Model(inputs=model.input, outputs=outputs, name=f"{model.name}_probe")


class MultiLevelKDModel(keras.Model):
    """Training wrapper combining task loss, 1x1 encoder FitNets KD, and binary DIST."""

    def __init__(
        self,
        student: keras.Model,
        teacher: keras.Model,
        feature_layers: Sequence[str] = ENCODER_FEATURE_LAYERS,
        task_loss_fn=dice_loss,
        lambda_feat: float = 1.0,
        lambda_out: float = 1.0,
        feat_metric: str = "mse",
        kd_tau: float = 1.0,
        kd_beta: float = 1.0,
        kd_gamma: float = 1.0,
        threshold: float = 0.5,
        name: str = "multi_level_kd",
    ) -> None:
        super().__init__(name=name)
        self.student = student
        self.teacher = teacher
        self.teacher.trainable = False
        self.feature_layers = tuple(feature_layers)
        self.task_loss_fn = task_loss_fn
        self.lambda_feat = float(lambda_feat)
        self.lambda_out = float(lambda_out)
        self.feat_metric = str(feat_metric)
        self.kd_tau = float(kd_tau)
        self.kd_beta = float(kd_beta)
        self.kd_gamma = float(kd_gamma)

        self.student_probe = _build_feature_probe(self.student, self.feature_layers)
        self.teacher_probe = _build_feature_probe(self.teacher, self.feature_layers)
        self.teacher_probe.trainable = False

        self.adapters: list[layers.Conv2D] = []
        for idx, (s_out, t_out) in enumerate(
            zip(self.student_probe.outputs[:-1], self.teacher_probe.outputs[:-1])
        ):
            t_channels = int(t_out.shape[-1])
            adapter = layers.Conv2D(
                t_channels,
                (1, 1),
                padding="same",
                kernel_initializer=KINIT,
                dtype="float32",
                name=f"kd_adapter_{idx}",
            )
            adapter.build(s_out.shape)
            self.adapters.append(adapter)

        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.task_loss_tracker = keras.metrics.Mean(name="task_loss")
        self.feat_loss_tracker = keras.metrics.Mean(name="feat_loss")
        self.out_loss_tracker = keras.metrics.Mean(name="out_loss")
        self.seg_metrics = get_metrics(threshold=threshold)

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.task_loss_tracker,
            self.feat_loss_tracker,
            self.out_loss_tracker,
            *self.seg_metrics,
        ]

    def call(self, inputs, training: bool = False):
        return self.student(inputs, training=training)

    def _compute_losses(self, x, y_true, training: bool):
        t_outs = self.teacher_probe(x, training=False)
        t_feats, t_pred = t_outs[:-1], t_outs[-1]

        s_outs = self.student_probe(x, training=training)
        s_feats, s_pred = s_outs[:-1], s_outs[-1]

        task_loss = tf.cast(self.task_loss_fn(y_true, s_pred), tf.float32)

        if self.lambda_feat > 0.0:
            proj_feats = [ad(f_s, training=training) for ad, f_s in zip(self.adapters, s_feats)]
            feat_loss = feature_kd_loss(proj_feats, t_feats, metric=self.feat_metric)
        else:
            feat_loss = tf.constant(0.0, dtype=tf.float32)

        if self.lambda_out > 0.0:
            out_loss = dist_loss_binary(
                t_pred,
                s_pred,
                tau=self.kd_tau,
                beta=self.kd_beta,
                gamma=self.kd_gamma,
                teacher_is_prob=True,
            )
        else:
            out_loss = tf.constant(0.0, dtype=tf.float32)

        total_loss = (
            task_loss
            + tf.cast(self.lambda_feat, tf.float32) * feat_loss
            + tf.cast(self.lambda_out, tf.float32) * out_loss
        )
        return total_loss, task_loss, feat_loss, out_loss, s_pred

    def _update_metrics(self, y_true, s_pred, total_loss, task_loss, feat_loss, out_loss):
        self.loss_tracker.update_state(total_loss)
        self.task_loss_tracker.update_state(task_loss)
        self.feat_loss_tracker.update_state(feat_loss)
        self.out_loss_tracker.update_state(out_loss)
        for metric in self.seg_metrics:
            metric.update_state(y_true, s_pred)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y_true = data
        trainable_vars = list(self.student.trainable_variables)
        if self.lambda_feat > 0.0:
            for adapter in self.adapters:
                trainable_vars.extend(adapter.trainable_variables)

        with tf.GradientTape() as tape:
            total_loss, task_loss, feat_loss, out_loss, s_pred = self._compute_losses(
                x, y_true, training=True
            )

        grads = tape.gradient(total_loss, trainable_vars)
        self.optimizer.apply_gradients(zip(grads, trainable_vars))
        return self._update_metrics(y_true, s_pred, total_loss, task_loss, feat_loss, out_loss)

    def test_step(self, data):
        x, y_true = data
        total_loss, task_loss, feat_loss, out_loss, s_pred = self._compute_losses(
            x, y_true, training=False
        )
        return self._update_metrics(y_true, s_pred, total_loss, task_loss, feat_loss, out_loss)


class StudentCheckpointCallback(keras.callbacks.Callback):
    """Save and restore pure student weights monitored on validation task loss."""

    def __init__(
        self,
        student: keras.Model,
        weights_path: str | Path,
        monitor: str = "val_task_loss",
        restore_best_weights: bool = True,
    ) -> None:
        super().__init__()
        self.student = student
        self.weights_path = Path(weights_path)
        self.monitor = monitor
        self.restore_best_weights = restore_best_weights
        self.best_value = float("inf")
        self.best_epoch: Optional[int] = None

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        val = float(current)
        if val < self.best_value:
            self.best_value = val
            self.best_epoch = epoch + 1
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            self.student.save_weights(str(self.weights_path))

    def on_train_end(self, logs=None) -> None:
        if self.restore_best_weights and self.weights_path.is_file():
            self.student.load_weights(str(self.weights_path))


def build_kd_wrapper(
    student: keras.Model,
    teacher: keras.Model,
    task_loss_name: str = "dice",
    lambda_feat: float = 1.0,
    lambda_out: float = 1.0,
    feat_metric: str = "mse",
    kd_tau: float = 1.0,
    kd_beta: float = 1.0,
    kd_gamma: float = 1.0,
    threshold: float = 0.5,
    lr: float = 1e-3,
) -> MultiLevelKDModel:
    """Build and compile a MultiLevelKDModel ready for Keras fit()."""
    kd_model = MultiLevelKDModel(
        student=student,
        teacher=teacher,
        task_loss_fn=get_loss(task_loss_name),
        lambda_feat=lambda_feat,
        lambda_out=lambda_out,
        feat_metric=feat_metric,
        kd_tau=kd_tau,
        kd_beta=kd_beta,
        kd_gamma=kd_gamma,
        threshold=threshold,
    )
    kd_model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr))
    return kd_model
