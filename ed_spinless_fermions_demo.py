r"""Exact diagonalization demo for a 1D spinless-fermion chain.

Model (periodic boundary conditions):

    H = -t * sum_i (c^\dagger_i c_{i+1} + c^\dagger_{i+1} c_i)
        + V * sum_i n_i n_{i+1}

This script demonstrates the standard ED workflow in condensed matter theory:
1) Build a symmetry sector (fixed particle number N).
2) Construct the Hamiltonian matrix in that many-body basis.
3) Diagonalize H to obtain many-body energies and eigenstates.

Only NumPy is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class EDResult:
    basis: List[int]
    hamiltonian: np.ndarray
    energies: np.ndarray
    eigenvectors: np.ndarray
    ground_state_energy: float


def popcount(x: int) -> int:
    """Count set bits in integer x."""
    return x.bit_count()


def generate_basis(num_sites: int, num_particles: int) -> List[int]:
    """Generate Fock states as bitstrings with fixed particle number."""
    states: List[int] = []
    for occ in combinations(range(num_sites), num_particles):
        state = 0
        for i in occ:
            state |= 1 << i
        states.append(state)
    return states


def is_occupied(state: int, site: int) -> bool:
    return ((state >> site) & 1) == 1


def apply_hop(state: int, i: int, j: int) -> Tuple[int, int] | None:
    r"""Apply c^\dagger_j c_i to |state>.

    Returns (new_state, fermionic_sign) if allowed, otherwise None.
    """
    if not is_occupied(state, i) or is_occupied(state, j):
        return None

    # Annihilate at i: sign from occupied sites to the left of i.
    left_i = popcount(state & ((1 << i) - 1))
    sign1 = -1 if (left_i % 2) else 1
    state_after_annihilation = state ^ (1 << i)

    # Create at j: sign from occupied sites to the left of j in the intermediate state.
    left_j = popcount(state_after_annihilation & ((1 << j) - 1))
    sign2 = -1 if (left_j % 2) else 1

    new_state = state_after_annihilation | (1 << j)
    return new_state, sign1 * sign2


def build_hamiltonian(num_sites: int, num_particles: int, t: float, v: float) -> Tuple[List[int], np.ndarray]:
    """Construct the Hamiltonian matrix in the fixed-N sector."""
    basis = generate_basis(num_sites, num_particles)
    dim = len(basis)
    index: Dict[int, int] = {state: p for p, state in enumerate(basis)}

    h = np.zeros((dim, dim), dtype=np.float64)

    for p, state in enumerate(basis):
        # Diagonal interaction term V * sum_i n_i n_{i+1}
        e_diag = 0.0
        for i in range(num_sites):
            j = (i + 1) % num_sites
            if is_occupied(state, i) and is_occupied(state, j):
                e_diag += v
        h[p, p] += e_diag

        # Hopping term -t * (c^\dagger_i c_{i+1} + h.c.)
        for i in range(num_sites):
            j = (i + 1) % num_sites

            # Hop i -> j contributes c^\dagger_j c_i
            hopped = apply_hop(state, i, j)
            if hopped is not None:
                new_state, sign = hopped
                q = index[new_state]
                h[q, p] += -t * sign

            # Hop j -> i contributes c^\dagger_i c_j
            hopped = apply_hop(state, j, i)
            if hopped is not None:
                new_state, sign = hopped
                q = index[new_state]
                h[q, p] += -t * sign

    # Ensure numerical Hermiticity (tiny roundoff guard)
    h = 0.5 * (h + h.T)
    return basis, h


def exact_diagonalization(num_sites: int, num_particles: int, t: float, v: float) -> EDResult:
    basis, h = build_hamiltonian(num_sites, num_particles, t, v)
    energies, eigenvectors = np.linalg.eigh(h)
    return EDResult(
        basis=basis,
        hamiltonian=h,
        energies=energies,
        eigenvectors=eigenvectors,
        ground_state_energy=float(energies[0]),
    )


def state_to_bitstring(state: int, num_sites: int) -> str:
    return format(state, f"0{num_sites}b")


def main() -> None:
    # Demo parameters (small enough for laptop ED)
    l = 8
    n = 4
    t = 1.0
    v = 2.0

    result = exact_diagonalization(num_sites=l, num_particles=n, t=t, v=v)

    print("=== Exact Diagonalization Demo: 1D Spinless Fermions ===")
    print(f"L (sites)               : {l}")
    print(f"N (particles)           : {n}")
    print(f"Hilbert space dimension : {len(result.basis)}")
    print(f"t (hopping)             : {t}")
    print(f"V (interaction)         : {v}")
    print()
    print(f"Ground-state energy E0  : {result.ground_state_energy:.10f}")
    print("Lowest 8 many-body energies:")
    for i, e in enumerate(result.energies[:8]):
        print(f"  E[{i}] = {e:.10f}")

    # Show dominant basis components of the ground state.
    gs = result.eigenvectors[:, 0]
    probs = np.abs(gs) ** 2
    order = np.argsort(probs)[::-1]

    print("\nTop 6 basis states in ground state |psi0>:")
    for k in order[:6]:
        print(
            f"  |{state_to_bitstring(result.basis[k], l)}>"
            f"  amplitude={gs[k]: .6f}  weight={probs[k]:.6f}"
        )


if __name__ == "__main__":
    main()
