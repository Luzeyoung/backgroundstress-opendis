#!/usr/bin/env python3
"""Utilities to apply spatially varying background stress fields exported by Module A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
from scipy.interpolate import RegularGridInterpolator

# pyexadis imports (available once OpenDiS/ is on PYTHONPATH)
from core.exadis.python.pyexadis_base import ExaDisNet, DisNetManager, CalForce


@dataclass
class StressFieldMeta:
    origin: np.ndarray
    spacing: float
    shape: Sequence[int]


class StressFieldSampler:
    """Interpolates a 3D stress tensor field saved in stress_field.npz."""

    def __init__(self, npz_path: Path, fill_value: float = 0.0) -> None:
        data = np.load(npz_path)
        if "stress" not in data:
            raise KeyError(f"'stress' array missing in {npz_path}")
        stress = np.array(data["stress"], dtype=np.float64)  # (3,3,nx,ny,nz)
        if stress.ndim != 5:
            raise ValueError("stress array must have shape (3,3,nx,ny,nz)")
        self.meta = StressFieldMeta(
            origin=np.array(data["grid_origin"], dtype=np.float64),
            spacing=float(data["grid_spacing"]),
            shape=tuple(int(v) for v in stress.shape[2:]),
        )
        # Move tensor indices to the end and flatten 3x3 -> 9 for interpolator
        stress = np.moveaxis(stress, (0, 1), (-2, -1)).reshape(*self.meta.shape, 9)
        axes = [self.meta.origin[d] + (np.arange(self.meta.shape[d]) + 0.5) * self.meta.spacing for d in range(3)]
        self._interp = RegularGridInterpolator(
            axes,
            stress,
            bounds_error=False,
            fill_value=fill_value,
        )

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Return Nx3x3 stress tensors interpolated at the requested positions."""
        points = np.atleast_2d(positions)
        values = self._interp(points).reshape(-1, 3, 3)
        return values

    def sample_voigt(self, positions: np.ndarray) -> np.ndarray:
        tensors = self.sample(positions)
        return tensors[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]  # xx yy zz yz xz xy


class CalForceBackgroundStress:
    """Decorator that adds Module-A background stress to an existing CalForce."""

    def __init__(self, state: dict, base_force: CalForce, sampler: StressFieldSampler) -> None:
        self.base_force = base_force
        self.sampler = sampler

    def PreCompute(self, N: DisNetManager, state: dict) -> dict:
        return self.base_force.PreCompute(N, state)

    def NodeForce(self, N: DisNetManager, state: dict, pre_compute: bool = True) -> dict:
        self.base_force.NodeForce(N, state, pre_compute)
        self._add_background_pk(N, state)
        return state

    def OneNodeForce(self, N: DisNetManager, state: dict, tag, update_state: bool = True) -> np.ndarray:
        applied0 = np.array(state.get("applied_stress", np.zeros(6)), copy=True)
        stress_voigt = self._sample_node_voigt(N, tag)
        state["applied_stress"] = applied0 + stress_voigt
        try:
            return self.base_force.OneNodeForce(N, state, tag, update_state)
        finally:
            state["applied_stress"] = applied0

    # ------------------------------------------------------------------
    def _add_background_pk(self, N: DisNetManager, state: dict) -> None:
        G = N.get_disnet(ExaDisNet)
        cell = G.cell
        rn = G.get_nodes_data()["positions"]
        segs = G.get_segs_data()
        segsnid = segs["nodeids"]
        r1 = np.array(cell.closest_image(Rref=np.array(cell.center()), R=rn[segsnid[:, 0]]))
        r2 = np.array(cell.closest_image(Rref=r1, R=rn[segsnid[:, 1]]))
        seg_mid = 0.5 * (r1 + r2)
        stress_tensors = self.sampler.sample(seg_mid)
        burgers = segs["burgers"]
        seg_vec = r2 - r1
        sigb = np.einsum("kij,kj->ki", stress_tensors, burgers, optimize=True)
        fpk = 0.5 * np.cross(sigb, seg_vec)
        forces = G.get_forces()
        np.add.at(forces, segsnid[:, 0], fpk)
        np.add.at(forces, segsnid[:, 1], fpk)
        state["nodeforces"] = forces

    def _sample_node_voigt(self, N: DisNetManager, tag) -> np.ndarray:
        G = N.get_disnet(ExaDisNet)
        tags = G.get_tags()
        idx = np.where((tags[:, 0] == tag[0]) & (tags[:, 1] == tag[1]))[0]
        if idx.size != 1:
            raise ValueError(f"Node tag {tag} not found")
        pos = G.get_positions()[idx]
        tensors = self.sampler.sample(pos)
        tensor = tensors.reshape(3, 3)
        return np.array([
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[1, 2],
            tensor[0, 2],
            tensor[0, 1],
        ])


def load_background_calforce(
    state: dict,
    base_force: CalForce,
    stress_field_path: Path,
    fill_value: float = 0.0,
) -> CalForceBackgroundStress:
    sampler = StressFieldSampler(stress_field_path, fill_value=fill_value)
    return CalForceBackgroundStress(state=state, base_force=base_force, sampler=sampler)