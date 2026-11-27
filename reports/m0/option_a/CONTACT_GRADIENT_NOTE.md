# ContactSystemFeature.contact_gradient — M0 Empirical Analysis

**Validation Status:** `unvalidated` — **Do NOT treat as force ground truth until validated against analytical Hertz contact and static equilibrium in M1.**

## 1. Observed Structure & Primitive Types

- Calling `ContactSystemFeature.contact_gradient(prim_type, out_geom)` populates `out_geom.instances()` with:
  - `i`: global vertex ID (`int32`), partitioned per object via `meta().find('global_vertex_offset')`.
  - `grad`: 3D gradient vector (`float64`, `Vector3`) per active stencil vertex.
- Supported primitive types (`10`): `['EE+F', 'PE+F', 'PP+F', 'PT+F', 'EE+N', 'PE+N', 'PP+N', 'PT+N', 'PH+F', 'PH+N']` (`+N` = IPC normal barrier, `+F` = IPC tangential friction).
- In the box-on-gel probe (`dt = 0.01 s`), both `PT+N` and `EE+N` carry substantial normal contact gradient; summing only `PT+N` would omit ~41% of the contact load.

## 2. Units & Sign Convention (Empirical 2-Timestep Probe)

| Quantity | `dt = 0.01 s` (14 steps) | `dt = 0.005 s` (28 steps) |
|---|---|---|
| Indenter actual `dz` (m) | `-0.0006982` | `-0.0006995` |
| Raw `indenter_grad_normal[z]` | `-1.527247e-04` | `-3.832120e-05` |
| Raw `indenter_grad_friction[z]` | `-3.263925e-10` | `-2.888505e-10` |
| Candidate force `-grad_z / dt^2` (N) | `+1.527251` | `+1.532860` |
| Global residual `(gel + indenter)_z` | `-2.711e-20` | `-1.355e-20` |

- **Observed dt^2 scaling ratio:** `3.9854` (expected `4.0000` for `grad(dt^2 * E_contact)`).
- **Interpretation (hypothesis for M1 validation):** `grad` is the gradient of the time-integrated incremental potential $\Delta t^2 E_{\mathrm{contact}}$ with units $\mathrm{J}\cdot\mathrm{s}^2/\mathrm{m} = \mathrm{N}\cdot\mathrm{s}^2 = \mathrm{kg}\cdot\mathrm{m}$. Since physical force is $\mathbf{F} = -\nabla_{\mathbf{x}} E_{\mathrm{contact}}$, the candidate contact force on a body $B$ is:
$$
\mathbf{F}_B = -\frac{1}{\Delta t^2} \sum_{p \in \text{all types}} \sum_{k:\, i_k \in B} \mathbf{g}_{p,k}
$$
- **Sign check:** At max downward indentation (`z < 0`), the gel pushes the indenter **upward (`+Z`)** (`+1.53 N`) and the indenter pushes the gel **downward (`-Z`)** (`-1.53 N`), matching the observed sign of `-grad / dt^2`.

## 3. Why This Remains Unvalidated Until M1

1. Zero sum across `gel + indenter` only proves internal action–reaction balance, not physical force accuracy.
2. Constrained boundary vertices (`is_fixed` on gel bottom) and `SoftTransformConstraint` penalty forces on the indenter must be checked for equilibrium against the summed contact force.
3. Must validate $F(\delta)$ against the analytical Hertz contact law $F = \frac{4}{3} E^* \sqrt{R}\delta^{3/2}$ in M1 (including friction and oblique loading).
