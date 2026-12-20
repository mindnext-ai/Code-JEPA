"""Persistent Cross-Round PUCT-MCTS Planner with JEPA Prior & Cross-World Mutation-Kill Gating.

Upgrades beyond `ShadowTreeSearcher`'s depth-1 greedy hill climbing (`search.py`):
  1. Maintains a persistent multi-depth search tree (`MCTSNode`) keyed by `node_id` & `state_hash`,
     enabling true cross-round backtracking to ancestor/sibling branches when a deep edit regresses.
  2. Uses the AlphaZero / LATS / SWE-Search PUCT selection rule:
       PUCT(s, a) = Q(s, a) + c_puct * P_JEPA(s, a) * sqrt(N(s)) / (1 + N(s, a))
     where `P_JEPA(s, a)` is a fast (~10-60 ms) JEPA latent prior / energy distribution over
     proposed actions so expensive Docker/Edge verifications focus on high-value paths.
  3. Integrates directly with `cross_world.admit_cross_probe()` (Layer-3 static hygiene +
     baseline mutation-kill admission) to reject rubber-stamp probes during leaf evaluation.
  4. Fully serializable (`export_tree()`) for post-hoc auditability.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .cross_world import ProbeRecord, admit_cross_probe


@dataclass
class ProposedAction:
    """Discrete candidate action proposed at a tree node (code edit, shell step, or UI diff)."""

    action_id: str
    summary: str
    payload: dict[str, Any] = field(default_factory=dict)
    jepa_energy: float = 0.0   # lower is better (e.g., defect_cos - goal_cos or regression risk)
    td_value: float = 0.5      # optional TD-MPC2 value estimate in [0, 1], higher is better


@dataclass
class LeafEvalResult:
    """Result from expensive real verification (tests / Docker / headless Edge / cross-world probe)."""

    value: float               # normalized reward in [0.0, 1.0], higher is better
    passed: bool               # True iff all public/verified contracts pass
    is_terminal: bool = False
    state_hash: str = ""
    files_snapshot: dict[str, str] = field(default_factory=dict)
    probe_record: ProbeRecord | None = None
    diagnostics: str = ""


@dataclass
class MCTSNode:
    node_id: int
    parent_id: int | None
    action_id: str | None
    action_summary: str
    state_hash: str
    depth: int
    prior_p: float = 1.0
    jepa_energy: float = 0.0
    td_value: float = 0.5
    visits: int = 0
    value_sum: float = 0.0
    best_subtree_value: float = 0.0
    verified: bool = False
    passed: bool = False
    is_terminal: bool = False
    expanded: bool = False
    probe_admitted: bool | None = None
    children: list[int] = field(default_factory=list)
    files_snapshot: dict[str, str] = field(default_factory=dict)
    diagnostics: str = ""

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else self.td_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "action_id": self.action_id,
            "action_summary": self.action_summary,
            "state_hash": self.state_hash,
            "depth": self.depth,
            "prior_p": round(self.prior_p, 4),
            "jepa_energy": round(self.jepa_energy, 4),
            "td_value": round(self.td_value, 4),
            "visits": self.visits,
            "q_value": round(self.q_value, 4),
            "best_subtree_value": round(self.best_subtree_value, 4),
            "verified": self.verified,
            "passed": self.passed,
            "is_terminal": self.is_terminal,
            "probe_admitted": self.probe_admitted,
            "children": list(self.children),
            "diagnostics": self.diagnostics,
        }


def compute_jepa_priors(
    actions: list[ProposedAction],
    *,
    temperature: float = 0.35,
    use_uniform: bool = False,
) -> list[float]:
    """Convert JEPA latent energies (lower=better) & TD values into a normalized prior P(s, a)."""
    if not actions:
        return []
    if use_uniform or len(actions) == 1:
        u = 1.0 / len(actions)
        return [u for _ in actions]
    temp = max(1e-4, float(temperature))
    logits = [(-a.jepa_energy + 0.5 * a.td_value) / temp for a in actions]
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in logits]
    z = sum(exps)
    if z <= 0.0:
        u = 1.0 / len(actions)
        return [u for _ in actions]
    return [e / z for e in exps]


def validate_cross_world_probe(
    *,
    probe_id: str,
    author_world: str,
    clause_id: str,
    public_contract_target: str,
    scope: str,
    probe_path: str,
    run_command: str,
    probe_source: str,
    baseline_exit_code: int,
    author_exit_code: int,
    peer_exit_code: int,
) -> ProbeRecord:
    """Thin bridge exposing `cross_world.admit_cross_probe` directly to MCTS leaf evaluators."""
    return admit_cross_probe(
        probe_id=probe_id,
        author_world=author_world,
        clause_id=clause_id,
        public_contract_target=public_contract_target,
        scope=scope,
        probe_path=probe_path,
        run_command=run_command,
        probe_source=probe_source,
        baseline_exit_code=baseline_exit_code,
        author_exit_code=author_exit_code,
        peer_exit_code=peer_exit_code,
    )


class PersistentPUCTSearcher:
    """Persistent multi-depth PUCT-MCTS with cross-round backtracking & JEPA priors."""

    def __init__(
        self,
        *,
        c_puct: float = 1.35,
        prior_temperature: float = 0.35,
        max_depth: int = 4,
        max_expansions_per_node: int = 4,
        use_uniform_prior: bool = False,
        prune_energy_margin: float | None = None,
    ) -> None:
        self.c_puct = float(c_puct)
        self.prior_temperature = float(prior_temperature)
        self.max_depth = max(1, int(max_depth))
        self.max_expansions_per_node = max(1, int(max_expansions_per_node))
        self.use_uniform_prior = bool(use_uniform_prior)
        self.prune_energy_margin = prune_energy_margin
        self.nodes: dict[int, MCTSNode] = {}
        self._next_id = 0
        self.verifications_used = 0
        self.pruned_actions = 0

    def _new_node(self, **kwargs: Any) -> MCTSNode:
        nid = self._next_id
        self._next_id += 1
        node = MCTSNode(node_id=nid, **kwargs)
        self.nodes[nid] = node
        return node

    def _puct_score(self, parent: MCTSNode, child: MCTSNode) -> float:
        parent_n = max(1, parent.visits)
        exploration = self.c_puct * child.prior_p * math.sqrt(parent_n) / (1.0 + child.visits)
        return child.q_value + exploration

    def _select_leaf(self, root_id: int) -> MCTSNode:
        cur = self.nodes[root_id]
        while cur.expanded and cur.children and not cur.is_terminal and cur.depth < self.max_depth:
            candidates = [self.nodes[cid] for cid in cur.children if not self.nodes[cid].is_terminal]
            if not candidates:
                break
            cur = max(candidates, key=lambda ch: self._puct_score(cur, ch))
        return cur

    def _backprop(self, node_id: int, value: float) -> None:
        cur_id: int | None = node_id
        v = float(max(0.0, min(1.0, value)))
        while cur_id is not None:
            n = self.nodes[cur_id]
            n.visits += 1
            n.value_sum += v
            if v > n.best_subtree_value:
                n.best_subtree_value = v
            cur_id = n.parent_id

    def search(
        self,
        *,
        root_state_hash: str,
        root_snapshot: dict[str, str],
        propose_fn: Callable[[MCTSNode], list[ProposedAction]],
        evaluate_fn: Callable[[MCTSNode, ProposedAction | None], LeafEvalResult],
        budget_verifications: int = 12,
        early_stop_on_pass: bool = True,
        min_children_per_expand: int = 1,
    ) -> dict[str, Any]:
        """Run persistent PUCT-MCTS within an explicit expensive-verification budget."""
        self.nodes.clear()
        self._next_id = 0
        self.verifications_used = 0
        self.pruned_actions = 0

        root = self._new_node(
            parent_id=None,
            action_id=None,
            action_summary="ROOT",
            state_hash=root_state_hash,
            depth=0,
            prior_p=1.0,
            files_snapshot=dict(root_snapshot),
        )
        root_eval = evaluate_fn(root, None)
        self.verifications_used += 1
        root.verified = True
        root.passed = bool(root_eval.passed)
        root.is_terminal = bool(root_eval.is_terminal)
        root.diagnostics = root_eval.diagnostics
        self._backprop(root.node_id, root_eval.value)
        best_node = root

        action_lookup: dict[int, ProposedAction] = {}
        iters = 0
        max_iters = max(24, budget_verifications * 8)
        while self.verifications_used < budget_verifications and iters < max_iters:
            iters += 1
            if early_stop_on_pass and best_node.passed:
                break
            leaf = self._select_leaf(root.node_id)
            if leaf.is_terminal or leaf.depth >= self.max_depth:
                # Re-visit exhausted terminal node slightly penalized so search backtracks cleanly
                self._backprop(leaf.node_id, min(leaf.q_value, 0.05))
                if leaf.node_id == root.node_id and leaf.expanded:
                    break
                continue

            if not leaf.verified:
                target = leaf
            elif not leaf.expanded:
                raw_actions = propose_fn(leaf)[: self.max_expansions_per_node]
                leaf.expanded = True
                if not raw_actions:
                    leaf.is_terminal = True
                    continue

                # Optional JEPA energy margin pruning (always keeps at least min_children_per_expand!)
                kept = raw_actions
                if self.prune_energy_margin is not None and not self.use_uniform_prior and len(raw_actions) > min_children_per_expand:
                    min_e = min(a.jepa_energy for a in raw_actions)
                    filt = [a for a in raw_actions if a.jepa_energy <= min_e + self.prune_energy_margin]
                    if len(filt) < min_children_per_expand:
                        filt = sorted(raw_actions, key=lambda a: a.jepa_energy)[:min_children_per_expand]
                    self.pruned_actions += len(raw_actions) - len(filt)
                    kept = filt

                priors = compute_jepa_priors(kept, temperature=self.prior_temperature, use_uniform=self.use_uniform_prior)
                for act, pr in zip(kept, priors):
                    child = self._new_node(
                        parent_id=leaf.node_id,
                        action_id=act.action_id,
                        action_summary=act.summary,
                        state_hash=f"{leaf.state_hash}->{act.action_id}",
                        depth=leaf.depth + 1,
                        prior_p=pr,
                        jepa_energy=act.jepa_energy,
                        td_value=act.td_value,
                        files_snapshot=dict(leaf.files_snapshot),
                    )
                    leaf.children.append(child.node_id)
                    action_lookup[child.node_id] = act

                # Verify the highest-prior unverified child immediately
                first_cid = max(leaf.children, key=lambda cid: self.nodes[cid].prior_p)
                target = self.nodes[first_cid]
            else:
                unverified = [self.nodes[cid] for cid in leaf.children if not self.nodes[cid].verified and not self.nodes[cid].is_terminal]
                if not unverified:
                    if leaf.node_id == root.node_id:
                        break
                    leaf.is_terminal = True
                    self._backprop(leaf.node_id, leaf.best_subtree_value)
                    continue
                target = max(unverified, key=lambda n: self._puct_score(leaf, n))

            res = evaluate_fn(target, action_lookup.get(target.node_id))
            self.verifications_used += 1
            target.verified = True
            target.passed = bool(res.passed)
            target.is_terminal = bool(res.is_terminal)
            if res.state_hash:
                target.state_hash = res.state_hash
            if res.files_snapshot:
                target.files_snapshot = dict(res.files_snapshot)
            target.diagnostics = res.diagnostics

            eff_val = res.value
            if res.probe_record is not None:
                target.probe_admitted = bool(res.probe_record.mutation_kill_passed)
                # Penalize rubber-stamp probes that fail mutation-kill admission
                if not res.probe_record.mutation_kill_passed:
                    eff_val = min(eff_val, 0.20)
                    target.passed = False

            self._backprop(target.node_id, eff_val)
            if (target.passed and not best_node.passed) or (
                target.passed == best_node.passed and eff_val > best_node.best_subtree_value
            ):
                best_node = target

        # Reconstruct winning trajectory from root -> best_node
        path: list[str] = []
        cur: MCTSNode | None = best_node
        while cur is not None:
            if cur.action_id is not None:
                path.append(cur.action_id)
            cur = self.nodes[cur.parent_id] if cur.parent_id is not None else None
        path.reverse()

        return {
            "found_pass": bool(best_node.passed),
            "best_node_id": best_node.node_id,
            "best_action_path": path,
            "best_depth": best_node.depth,
            "best_value": round(best_node.q_value, 4),
            "verifications_used": self.verifications_used,
            "pruned_actions": self.pruned_actions,
            "nodes_created": len(self.nodes),
            "tree": self.export_tree(),
        }

    def export_tree(self) -> list[dict[str, Any]]:
        return [self.nodes[nid].to_dict() for nid in sorted(self.nodes.keys())]
