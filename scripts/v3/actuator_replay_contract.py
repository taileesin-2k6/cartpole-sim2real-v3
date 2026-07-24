"""Pure validation helpers for V3 actuator replay contracts."""

from __future__ import annotations

import math


APPROVED_CART_COMPONENT_MASS_RANGE_KG = (0.172, 0.207)
# No separate belt offset is applied at runtime. Moving mass is the complete
# translated mass hypothesis and equals Isaac cart-body mass plus pole mass.
APPROVED_BELT_EQUIVALENT_MASS_KG = 0.0
APPROVED_POLE_MASS_KG = 0.153
APPROVED_MOVING_MASS_NOMINAL_KG = 0.348
APPROVED_MOVING_MASS_ENDPOINTS_KG = (0.325, 0.360)
APPROVED_MOVING_MASS_SENSITIVITY_POINTS_KG = (0.325, 0.332, 0.339, 0.346, 0.353, 0.360)


def evaluation_provenance(*, reused_heldout: bool) -> dict[str, object]:
    """Describe whether a replay may participate in final artifact promotion."""
    if reused_heldout:
        return {
            "evaluation_scope": "expanded_reused_heldout_diagnostic",
            "heldout_used_for_training_or_filter_selection": True,
            "promotion_eligible": False,
        }
    return {
        "evaluation_scope": "expanded_untouched_heldout",
        "heldout_used_for_training_or_filter_selection": False,
        "promotion_eligible": True,
    }


def physics_tick_indices(*, num_policy_steps: int, decimation: int) -> list[int]:
    """Return the real-log sample index for every physics tick in a replay."""
    if num_policy_steps < 0 or decimation <= 0:
        raise ValueError("num_policy_steps must be non-negative and decimation must be positive")
    return list(range(num_policy_steps * decimation))


def validate_mass_contract(
    artifact_mass_kg: float,
    evaluation_mass_kg: float,
    *,
    sensitivity_only: bool,
) -> str:
    """Validate that a nominal replay or an explicit endpoint sensitivity is requested."""
    matches = math.isclose(artifact_mass_kg, evaluation_mass_kg, rel_tol=0.0, abs_tol=1e-12)
    if not sensitivity_only:
        if not matches:
            raise ValueError("artifact moving mass does not match replay nominal mass")
        return "nominal"

    if matches:
        raise ValueError("mass sensitivity evaluation mass must differ from artifact nominal mass")
    if not any(
        math.isclose(evaluation_mass_kg, endpoint, rel_tol=0.0, abs_tol=1e-12)
        for endpoint in APPROVED_MOVING_MASS_SENSITIVITY_POINTS_KG
    ):
        raise ValueError(
            "mass sensitivity evaluation must use an approved endpoint: "
            f"{APPROVED_MOVING_MASS_SENSITIVITY_POINTS_KG}"
        )
    return "mass_sensitivity_only"
