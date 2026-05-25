# ExactDiagonalization

A minimal Python exact-diagonalization (ED) demo for condensed matter many-body Hamiltonians.

## Demo included

`ed_spinless_fermions_demo.py` builds and diagonalizes a standard 1D spinless-fermion model in a fixed-particle-number sector:

\[
H = -t \sum_i (c^\dagger_i c_{i+1} + c^\dagger_{i+1} c_i) + V \sum_i n_i n_{i+1}.
\]

It demonstrates the standard ED workflow:

1. Build the many-body basis with fixed particle number `N`.
2. Construct the Hamiltonian matrix in that basis.
3. Diagonalize with `numpy.linalg.eigh` to obtain the many-body energies.

## Run

```bash
python3 ed_spinless_fermions_demo.py
```

You should see:

- Hilbert-space size for the chosen sector.
- Ground-state energy.
- Several low-lying many-body energy eigenvalues.
- Dominant basis components of the ground state.
