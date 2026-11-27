# pyuipc Installed API Inventory

- **Package dir:** `D:\Desktop\projects\segment_gaussian\dualtac_twin\.venv\Lib\site-packages\uipc`
- **Version:** `0.0.29`
- **Bundled Blender/example files in wheel:** `0`

## Verification Summary

| Item | Status | Evidence |
|---|---|---|
| `uipc_version` | **verified** | `"0.0.29"` |
| `cuda_engine` | **verified** | `"uipc.Engine"` |
| `constitutions_fem` | **verified** | `["ARAP", "AffineBodyConstitution", "AffineBodyDrivingPrismaticJoint", "AffineBodyDrivingRevoluteJoint", "AffineBodyExternalBodyForce", "A...` |
| `affine_body` | **verified** | `["AffineBodyConstitution", "AffineBodyDrivingPrismaticJoint", "AffineBodyDrivingRevoluteJoint", "AffineBodyExternalBodyForce", "AffineBod...` |
| `constraints_soft_or_stitch` | **verified** | `["Constraint", "ExternalArticulationConstraint", "SoftPositionConstraint", "SoftTransformConstraint", "SoftVertexEdgeStitch", "SoftVertex...` |
| `per_element_material_attrs` | **verified** | `{"methods": ["clear", "create", "destroy", "find", "reserve", "resize", "share", "size", "to_json", "topo"], "names": [], "found_candidat...` |
| `animator_motion_control` | **verified** | `{"animation_count": "animation_count(self: uipc._native.pyuipc.core.Animator) -> int |  | Get the number of animated objects. | Returns",...` |
| `fixed_vertex_attr` | **verified** | `{"vertices": {"is_fixed": {"type": "AttributeSlotI32", "view_writable": true}, "thickness": {"type": "AttributeSlotFloat", "view_writable...` |
| `contact_force_output_api` | **partial** | `{"uipc": ["Engine", "World", "backend"], "uipc.backend": ["AnimatorVisitor", "WorldVisitor"], "uipc.builtin": ["Constraint", "backend_abd...` |

## `Scene.default_config()` (Verbatim)

```json
{
  "cfl": {
    "enable": 0
  },
  "collision_detection": {
    "method": "info_stackless_bvh"
  },
  "contact": {
    "adaptive": {
      "init_kappa": 1000000000.0,
      "kappa_eval_scale": 1e-16,
      "max_kappa": 100000000000.0,
      "min_kappa": 100000000.0
    },
    "al-ipc": {
      "alpha_lower_bound": 1e-06,
      "decay_factor": 0.3,
      "mu_scale_abd": 100000.0,
      "mu_scale_diag_norm": 0.1,
      "mu_scale_fem": 50000000.0,
      "mu_scale_mode": "per_vertex",
      "toi_threshold": 0.1
    },
    "constitution": "ipc",
    "d_hat": 0.01,
    "d_hat_relative": 0.0,
    "enable": 1,
    "eps_velocity": 0.01,
    "eps_velocity_relative": 0.0,
    "friction": {
      "enable": 1
    }
  },
  "diff_sim": {
    "enable": 0
  },
  "dt": 0.01,
  "extras": {
    "debug": {
      "dump_linear_pcg": 0,
      "dump_linear_system": 0,
      "dump_mas_matrices": 0,
      "dump_surface": 0
    },
    "strict_mode": {
      "enable": 0
    }
  },
  "gravity": [
    [
      0.0
    ],
    [
      -9.8
    ],
    [
      0.0
    ]
  ],
  "integrator": {
    "type": "bdf1"
  },
  "line_search": {
    "max_iter": 8,
    "report_energy": 0
  },
  "linear_system": {
    "check_interval": 5,
    "fem_preconditioner": "diag",
    "solver": "fused_pcg",
    "tol_rate": 0.001,
    "use_cuda_graph": 1
  },
  "newton": {
    "ccd_tol": 1.0,
    "max_iter": 1024,
    "min_iter": 0,
    "semi_implicit": {
      "K_min": 6,
      "beta_tol": 0.001,
      "enable": 1
    },
    "transrate_tol": 0.1,
    "use_adaptive_tol": 0,
    "velocity_tol": 0.05,
    "velocity_tol_relative": 0.0
  },
  "sanity_check": {
    "enable": 1,
    "mode": "normal"
  }
}
```

## Constitutions

- `ARAP`: ARAP (As-Rigid-As-Possible) constitution for elastic deformation.
- `AffineBodyConstitution`: AffineBodyConstitution for rigid body simulation with affine transformations.
- `AffineBodyDrivingPrismaticJoint`: AffineBodyDrivingPrismaticJoint constitution for driving prismatic (sliding) joints between affine bodies.
- `AffineBodyDrivingRevoluteJoint`: AffineBodyDrivingRevoluteJoint constitution for driving revolute (hinge) joints between affine bodies.
- `AffineBodyExternalBodyForce`: IConstitution interface for all constitution types (material models and constraints).
- `AffineBodyFixedJoint`: AffineBodyFixedJoint constitution for fixed (rigid) joints between affine bodies.
- `AffineBodyPrismaticJoint`: AffineBodyPrismaticJoint constitution for prismatic (sliding) joints between affine bodies.
- `AffineBodyPrismaticJointExternalForce`: Applies external force along the prismatic joint axis between two connected affine bodies.
- `AffineBodyPrismaticJointLimit`: AffineBodyPrismaticJointLimit cubic penalty limit on prismatic joint value.
- `AffineBodyRevoluteJoint`: AffineBodyRevoluteJoint constitution for revolute (hinge) joints between affine bodies.
- `AffineBodyRevoluteJointExternalForce`: Applies external torque around the revolute joint axis between two connected affine bodies.
- `AffineBodyRevoluteJointLimit`: AffineBodyRevoluteJointLimit cubic penalty limit on revolute joint angle.
- `AffineBodyRod`: Codimensional 1D (rod) affine body constitution. |  | Convenience subclass of AffineBodyConstitution for edge meshes (polylines) | treated as thin rods with a circular cross-section of a given radius.
- `AffineBodyShell`: Codimensional 2D (shell) affine body constitution. |  | Convenience subclass of AffineBodyConstitution for open triangle meshes | treated as thin shells with a given thickness.
- `AffineBodySphericalJoint`: AffineBodySphericalJoint constitution for ball-and-socket joints between affine bodies. | Constrains only the translational degrees of freedom (anchor points coincide), | while allowing free relative rotation.
- `Constraint`: Constraint base class for simulation constraints.
- `DiscreteShellBending`: DiscreteShellBending constitution for shell bending energy.
- `ElasticModuli`: ElasticModuli class for elastic material parameters (Lame parameters).
- `ElasticModuli2D`: ElasticModuli2D class for codim 2D elastic material parameters (Lame parameters).
- `Empty`: Empty constitution (no material properties, used for mass-only elements).
- `ExternalArticulationConstraint`: External articulation constraint for incorporating external kinetic energy into the IPC system. |  | Controls motion of affine bodies by prescribing articulation DOFs (joint positions, angles, etc.). | Kinetic energy: K = 1/2(delta_theta - delta_theta_tilde)^T M^t (delta_theta - delta_theta_tilde).
- `FiniteElementConstitution`: FiniteElementConstitution base class for finite element material models.
- `FiniteElementExternalForce`: IConstitution interface for all constitution types (material models and constraints).
- `FiniteElementExtraConstitution`: FiniteElementExtraConstitution base class for extra finite element constitutions (e.g., bending).
- `HookeanSpring`: HookeanSpring constitution for linear elastic spring behavior.
- `IConstitution`: IConstitution interface for all constitution types (material models and constraints).
- `InterAffineBodyConstitution`: InterAffineBodyConstitution base class for constitutions between affine bodies (e.g., joints).
- `InterAffineBodyExtraConstitution`: InterAffineBodyExtraConstitution base class for extra constitutions on inter-affine-body geometries.
- `InterPrimitiveConstitution`: InterPrimitiveConstitution base class for constitutions between primitives (e.g., stitching).
- `KirchhoffRodBending`: KirchhoffRodBending constitution for rod bending energy.
- `LinearMotor`: LinearMotor constraint for applying linear motion to affine bodies.
- `NeoHookeanShell`: NeoHookeanShell constitution for neo-Hookean shell material.
- `Particle`: Particle constitution for point-mass simulation.
- `RotatingMotor`: RotatingMotor constraint for applying rotational motion to affine bodies.
- `SoftPositionConstraint`: SoftPositionConstraint for constraining vertex positions with soft (penalty-based) constraints.
- `SoftTransformConstraint`: SoftTransformConstraint for constraining affine transforms with soft (penalty-based) constraints.
- `SoftVertexEdgeStitch`: SoftVertexEdgeStitch: (vertex, edge) pairs form triangles with NeoHookeanShell energy. UID 29.
- `SoftVertexStitch`: SoftVertexStitch constitution for stitching vertices between geometries with soft constraints.
- `SoftVertexTriangleStitch`: SoftVertexTriangleStitch: (vertex, triangle) pairs form tetrahedra with StableNeoHookean energy. UID 30.
- `StableNeoHookean`: StableNeoHookean constitution for stable neo-Hookean hyperelastic material.
- `StrainLimitingBaraffWitkinShell`: StrainLimitingBaraffWitkinShell constitution with strain limiting (Baraff-Witkin method).
- `StrainPlasticDiscreteShellBending`: StrainPlasticDiscreteShellBending constitution for shell bending with strain-threshold plastic rest-angle evolution.
- `StressPlasticDiscreteShellBending`: StressPlasticDiscreteShellBending constitution for stress-based ECI shell bending plasticity.
