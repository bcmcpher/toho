"""The steps of a fitted `TohoHarmonizer`, in the order in which `transform()` applies them.

`transform()` runs the list from `model_steps()` forward, and `inverse_transform()` runs it in reverse.
`adapt_unseen_site()` uses the same steps. A step is a view of the fitted attributes of the model. Build
the list for each call and do not store it, because `adapt_unseen_site()` changes those attributes.

A model with crossed or sequential batch columns has an outer list from `batch_steps()`. Each internal
harmonizer is one step of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

import numpy as np
import pandas as pd

from toho.covariates import CovariateDesignEncoder
from toho.inputs import ResolvedInputs
from toho.longitudinal import RowJacobian
from toho.nuisance import ContinuousNuisanceModel
from toho.quantile import QuantileBarycenterMap
from toho.transport import BuresWassersteinMap

if TYPE_CHECKING:
    from toho.estimator import TohoHarmonizer

R = TypeVar("R")
R_contra = TypeVar("R_contra", contravariant=True)


class Step(Protocol[R_contra]):
    """An invertible change of the values of each row. `rows` holds the context of the rows."""

    def forward(self, values: np.ndarray, rows: R_contra) -> np.ndarray: ...

    def inverse(self, values: np.ndarray, rows: R_contra) -> np.ndarray: ...


@dataclass(frozen=True)
class Undo(Generic[R]):
    """The given step with its two directions swapped."""

    step: Step[R]

    def forward(self, values: np.ndarray, rows: R) -> np.ndarray:
        return self.step.inverse(values, rows)

    def inverse(self, values: np.ndarray, rows: R) -> np.ndarray:
        return self.step.forward(values, rows)


def run_forward(steps: Sequence[Step[R]], values: np.ndarray, rows: R) -> np.ndarray:
    """Apply `steps` in order."""
    for step in steps:
        values = step.forward(values, rows)
    return values


def run_inverse(steps: Sequence[Step[R]], values: np.ndarray, rows: R) -> np.ndarray:
    """Exact inverse of `run_forward()` for the same steps and rows."""
    for step in reversed(steps):
        values = step.inverse(values, rows)
    return values


@dataclass(frozen=True)
class Rows:
    """Labels and predicted effects of each row. The effects are in the units of the residuals."""

    sites: np.ndarray | None
    parents: list[np.ndarray] | None  # labels per parent batch column, coarsest first
    design: np.ndarray | None  # protected covariates
    covariate: np.ndarray
    subject: np.ndarray | None  # None when the model is not longitudinal
    nuisance: np.ndarray | None

    def take(self, index: np.ndarray) -> Rows:
        """Return the context of the rows that `index` selects."""

        def pick(part: np.ndarray | None) -> np.ndarray | None:
            return part[index] if part is not None else None

        return Rows(
            sites=pick(self.sites),
            parents=[p[index] for p in self.parents] if self.parents is not None else None,
            design=pick(self.design),
            covariate=self.covariate[index],
            subject=pick(self.subject),
            nuisance=pick(self.nuisance),
        )


@dataclass(frozen=True)
class RemoveEffects:
    """Remove covariate effects. In a longitudinal model, also standardize and remove subject effects."""

    center: np.ndarray | None
    scale: np.ndarray | None

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        if rows.subject is None:
            return np.asarray(values - rows.covariate, dtype=np.float64)
        assert self.center is not None and self.scale is not None
        return np.asarray((values - self.center) / self.scale - rows.covariate - rows.subject, dtype=np.float64)

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        out = values + rows.covariate
        if rows.subject is not None:
            assert self.center is not None and self.scale is not None
            out = (out + rows.subject) * self.scale + self.center
        return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True)
class RemoveNuisance:
    """Remove the nuisance effect, if the model has one."""

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        return values if rows.nuisance is None else values - rows.nuisance

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        return values if rows.nuisance is None else values + rows.nuisance


def site_offset_rows(sites: np.ndarray, offsets: Mapping[str, np.ndarray], n_features: int) -> np.ndarray:
    """Return the offset of the site of each row. The offset of an unknown site is zero."""
    out = np.zeros((len(sites), n_features), dtype=np.float64)
    for name, offset in offsets.items():
        out[sites == name] = offset
    return out


@dataclass(frozen=True)
class RemoveScale:
    """Remove the intercept and site offsets, then divide by the scale that the covariates predict."""

    beta: np.ndarray
    log_clip: float
    intercept: np.ndarray
    offsets: Mapping[str, np.ndarray]

    def predicted_scale(self, design: np.ndarray | None) -> np.ndarray:
        assert design is not None
        log_var = np.clip(design @ self.beta, -2.0 * self.log_clip, 2.0 * self.log_clip)
        return np.asarray(np.exp(0.5 * log_var), dtype=np.float64)

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        offsets = site_offset_rows(rows.sites, self.offsets, values.shape[1])
        return np.asarray((values - offsets - self.intercept) / self.predicted_scale(rows.design))

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        offsets = site_offset_rows(rows.sites, self.offsets, values.shape[1])
        return np.asarray(values * self.predicted_scale(rows.design) + offsets + self.intercept)


@dataclass(frozen=True)
class MapQuantiles:
    """Move the quantiles of each site onto the target quantiles."""

    quantile_map: QuantileBarycenterMap

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        return self.quantile_map.transform(values, rows.sites)

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        return self.quantile_map.inverse_transform(values, rows.sites)


@dataclass(frozen=True)
class Standardize:
    """Subtract the pooled mean and divide by the pooled scale."""

    mean: np.ndarray
    scale: np.ndarray

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        return np.asarray((values - self.mean) / self.scale, dtype=np.float64)

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        return np.asarray(values * self.scale + self.mean, dtype=np.float64)


@dataclass(frozen=True)
class MapSites:
    """Apply the Bures-Wasserstein map of each site, or of its finest known parent batch."""

    bw_map: BuresWassersteinMap

    def forward(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        return self.bw_map.transform(values, rows.sites, parent_levels=rows.parents)

    def inverse(self, values: np.ndarray, rows: Rows) -> np.ndarray:
        assert rows.sites is not None
        return self.bw_map.inverse_transform(values, rows.sites, parent_levels=rows.parents)


def effect_step(model: TohoHarmonizer) -> RemoveEffects:
    """Return the step that removes covariate and subject effects."""
    return RemoveEffects(model.long_mu_, model.long_sd_)


def scale_step(model: TohoHarmonizer) -> RemoveScale | None:
    """Return the step of a heteroscedastic model that removes site offsets and scale."""
    if not model.heteroscedastic_active_ or model.scale_target_intercept_ is None:
        return None
    assert model.scale_beta_ is not None
    return RemoveScale(
        model.scale_beta_, model.scale_log_clip, model.scale_target_intercept_, model.scale_site_offsets_
    )


def quantile_step(model: TohoHarmonizer) -> MapQuantiles | None:
    """Return the quantile step, if it is active."""
    if not model.quantile_active_ or model.quantile_map_ is None:
        return None
    return MapQuantiles(model.quantile_map_)


def site_steps(model: TohoHarmonizer) -> list[Step[Rows]]:
    """List the steps that harmonize residuals between sites. The list is empty for a model without sites."""
    if not model.has_site_ or model.bw_map_ is None:
        return []
    scale, quantile = scale_step(model), quantile_step(model)
    standardize = Standardize(model.resid_mean_, model.resid_scale_)
    steps: list[Step[Rows]] = []
    if scale is not None:
        steps.append(scale)
    if quantile is not None:
        steps.append(quantile)
    steps += [standardize, MapSites(model.bw_map_), Undo(standardize)]
    if scale is not None:
        # Without its offsets, this step restores the scale but not the offsets of the sites
        steps.append(Undo(RemoveScale(scale.beta, scale.log_clip, scale.intercept, offsets={})))
    return steps


def model_steps(model: TohoHarmonizer) -> list[Step[Rows]]:
    """List all steps of a model with one site column, nested site columns or no sites."""
    effects = effect_step(model)
    return [effects, RemoveNuisance(), *site_steps(model), Undo(effects)]


def inverse_jacobian(model: TohoHarmonizer, values: np.ndarray, rows: Rows) -> RowJacobian:
    """Return the derivative of `run_inverse(site_steps(model), values, rows)` at `values`.

    This function repeats the order of `site_steps()`. Change both together.
    """
    n_rows, n_p = values.shape
    if not site_steps(model):
        ones = np.ones((n_rows, n_p), dtype=np.float64)
        return RowJacobian(ones, [np.eye(n_p)], np.zeros(n_rows, dtype=np.intp), ones)
    assert rows.sites is not None and model.bw_map_ is not None
    keys = np.column_stack([rows.sites.astype(str), *[p.astype(str) for p in rows.parents or ()]])
    combos, index = np.unique(keys, axis=0, return_inverse=True)
    probe = np.vstack([np.eye(n_p), np.zeros((1, n_p))])
    matrices = []
    for combo in combos:
        labels = [np.full(n_p + 1, name) for name in combo]
        out = model.bw_map_.inverse_transform(probe, labels[0], parent_levels=labels[1:] or None)
        matrices.append((out[:-1] - out[-1]).T)

    scale, quantile = scale_step(model), quantile_step(model)
    predicted = scale.predicted_scale(rows.design) if scale is not None else np.ones((n_rows, n_p))
    left = predicted * model.resid_scale_
    if quantile is not None:
        if scale is not None:
            values = (values - scale.intercept) / predicted
        standardize = Standardize(model.resid_mean_, model.resid_scale_)
        before = run_inverse([standardize, MapSites(model.bw_map_), Undo(standardize)], values, rows)
        left = left * quantile.quantile_map.inverse_slope(before, rows.sites)
    return RowJacobian(left, matrices, index.reshape(-1), 1.0 / (predicted * model.resid_scale_))


@dataclass(frozen=True)
class BatchRows:
    """The checked inputs of a model with crossed or sequential batch columns."""

    batches: dict[str, np.ndarray]
    covars: pd.DataFrame | np.ndarray | None
    nuisance: pd.DataFrame | np.ndarray | None
    subjects: np.ndarray | None
    slopes: np.ndarray | None
    # False for a row with a batch level whose effect the model cannot remove
    usable: np.ndarray


@dataclass(frozen=True)
class RemoveJointMean:
    """Remove the additive mean effects of all crossed batch columns."""

    mean_model: ContinuousNuisanceModel
    batch_cols: Sequence[str]
    encoder: CovariateDesignEncoder

    def _effect(self, values: np.ndarray, rows: BatchRows) -> np.ndarray:
        table = pd.DataFrame({col: rows.batches[col] for col in self.batch_cols})
        design = self.encoder.transform(rows.covars)
        return self.mean_model.predict_effect(table, design, values.shape[0], values.shape[1])

    def forward(self, values: np.ndarray, rows: BatchRows) -> np.ndarray:
        return np.asarray(values - self._effect(values, rows))

    def inverse(self, values: np.ndarray, rows: BatchRows) -> np.ndarray:
        return np.asarray(values + self._effect(values, rows))


@dataclass(frozen=True)
class RunStage:
    """Apply an internal harmonizer to one batch column and the parents of that column."""

    stage: TohoHarmonizer
    col: str | None  # None for a stage that removes only the nuisance effect
    parent_cols: Sequence[str]

    def sites(self, batches: Mapping[str, np.ndarray]) -> np.ndarray | dict[str, np.ndarray] | None:
        """Return the labels that the stage uses, in the form of the `sites` argument."""
        if self.col is None:
            return None
        if self.parent_cols:
            return {c: batches[c] for c in [*self.parent_cols, self.col]}
        return batches[self.col]

    def _inputs(self, values: np.ndarray, rows: BatchRows) -> ResolvedInputs:
        labels = self.sites(rows.batches)
        return ResolvedInputs(
            x=values,
            sites=None if isinstance(labels, dict) else labels,
            batches=labels if isinstance(labels, dict) else None,
            covars=rows.covars,
            nuisance=rows.nuisance if self.stage.nuisance_active_ else None,
            subjects=rows.subjects,
            slopes=rows.slopes,
            feature_cols=None,
        )

    def forward(self, values: np.ndarray, rows: BatchRows) -> np.ndarray:
        return self.stage._run_steps(self._inputs(values, rows), usable=rows.usable)

    def inverse(self, values: np.ndarray, rows: BatchRows) -> np.ndarray:
        return self.stage._run_steps(self._inputs(values, rows), usable=rows.usable, inverse=True)


def batch_steps(model: TohoHarmonizer) -> list[Step[BatchRows]]:
    """List the outer steps of a model with crossed or sequential batch columns."""
    steps: list[Step[BatchRows]] = []
    if model.joint_batch_mean_model_ is not None and model.joint_batch_mean_cols_:
        steps.append(
            RemoveJointMean(
                model.joint_batch_mean_model_, model.joint_batch_mean_cols_, model.covariate_encoder_
            )
        )
    stages = zip(model.batch_stages_, model.batch_stage_cols_, model.batch_stage_parent_cols_, strict=True)
    steps += [RunStage(stage, col, parents) for stage, col, parents in stages]
    return steps
