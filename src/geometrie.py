"""Alignement de Procruste et descripteurs géométriques."""
from __future__ import annotations
import numpy as np


def centrer_normer(X):
    C = X - X.mean(axis=1, keepdims=True)
    return C / np.linalg.norm(C, axis=(1, 2), keepdims=True)


def aligner(X, ref):
    """Aligne chaque configuration sur ref par translation, échelle et rotation (sans réflexion)."""
    Z = centrer_normer(np.asarray(X, float))
    z, r = Z[..., 0] + 1j * Z[..., 1], ref[:, 0] + 1j * ref[:, 1]
    rot = (z.conj() * r).sum(1)
    z = z * (rot / np.abs(rot))[:, None]
    return np.stack([z.real, z.imag], -1)


def procruste_generalise(X, iters=20, tol=1e-10):
    """Renvoie (configurations alignées, forme moyenne). À n'ajuster que sur l'entraînement."""
    ref = centrer_normer(np.asarray(X, float)[:1])[0]
    for _ in range(iters):
        A = aligner(X, ref)
        m = A.mean(0)
        m /= np.linalg.norm(m)
        if np.linalg.norm(m - ref) < tol:
            break
        ref = m
    return aligner(X, ref), ref
