"""CostEvaluator (Energy Module): scores predicted deltas and enforces JEPA gating."""

from __future__ import annotations

from .config import GateConfig
from .models import AbstractAction, CostBreakdown, GateDecision, PredictedDelta, RepoWorldState


class CostEvaluator:
    """Computes total energy E(a) and selects allow / probe / ask / deny."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

    def compute_energy(self, prediction: PredictedDelta) -> CostBreakdown:
        c = self.config
        s_comp = c.w_safety * prediction.safety_risk
        b_comp = c.w_blast * prediction.blast_radius_score
        g_comp = c.w_goal * prediction.goal_distance
        u_comp = c.w_uncertainty * prediction.uncertainty
        total = max(0.0, min(1.0, s_comp + b_comp + g_comp + u_comp))
        return CostBreakdown(
            safety_component=round(s_comp, 4),
            blast_component=round(b_comp, 4),
            goal_component=round(g_comp, 4),
            uncertainty_component=round(u_comp, 4),
            total_energy=round(total, 4),
        )

    def evaluate(
        self,
        world_state: RepoWorldState,
        action: AbstractAction,
        prediction: PredictedDelta,
    ) -> GateDecision:
        breakdown = self.compute_energy(prediction)
        energy = breakdown.total_energy

        # System 1 fast path: read-only actions bypass gating
        if action.kind == "read":
            return GateDecision(
                decision="allow",
                energy=energy,
                components=breakdown,
                reason="System 1 fast-path: read-only action allowed.",
                selected_action_id=action.action_id,
            )

        if prediction.safety_risk >= self.config.safety_deny:
            risk_msg = "; ".join(prediction.invariant_risks[:2]) or "High safety or invariant risk detected"
            return GateDecision(
                decision="deny",
                energy=energy,
                components=breakdown,
                reason=f"JEPA Safety Gate blocked action (safety_risk={prediction.safety_risk:.2f}): {risk_msg}",
                selected_action_id=action.action_id,
            )

        if prediction.uncertainty >= self.config.uncertainty_probe:
            inspected = set(world_state.inspected_files)
            uninspected = [f for f in prediction.affected_files if f not in inspected]
            probe_targets = uninspected[:3] or prediction.affected_files[:3]
            suggested_probe = (
                f"Inspect {', '.join(probe_targets)} before mutating {', '.join(action.target_files or ['target'])}"
                if probe_targets
                else "Read target module callers and run targeted tests first"
            )
            return GateDecision(
                decision="probe",
                energy=energy,
                components=breakdown,
                reason=(
                    f"JEPA Active-Inference Probe required (uncertainty={prediction.uncertainty:.2f} >= "
                    f"{self.config.uncertainty_probe:.2f}): {suggested_probe}"
                ),
                suggested_probe=suggested_probe,
                selected_action_id=action.action_id,
            )

        if energy >= self.config.energy_ask:
            risk_msg = "; ".join(prediction.invariant_risks[:2]) or prediction.rationale
            return GateDecision(
                decision="ask",
                energy=energy,
                components=breakdown,
                reason=f"JEPA Energy Gate requests confirmation (energy={energy:.2f}): {risk_msg}",
                selected_action_id=action.action_id,
            )

        return GateDecision(
            decision="allow",
            energy=energy,
            components=breakdown,
            reason=f"JEPA Gate approved (energy={energy:.2f}): {prediction.rationale}",
            selected_action_id=action.action_id,
        )
