"""All AppleCiDEr model agents as MCP tools, for SkyPortal's assistant or any MCP client.

The language model is the client's (SkyPortal's assistant runs its own); nothing here
calls an LLM. Object tools are shared; each registered model adds `<model>_triage` (rule
verdict + evidence + reading guide) and its own tools.

Run:  applecider-agents mcp [--transport stdio|streamable-http] [--port 8765] [--models flare,...]
"""
from __future__ import annotations
import json
from mcp.server.mcpserver import MCPServer
from . import registry
from .object_tools import OBJECT_TOOLS


def _j(d):
    return json.loads(json.dumps(d, default=float))


def build(models=None) -> MCPServer:
    names = models or ["flare"]
    server = MCPServer("applecider", title="AppleCiDEr model agents",
                       instructions="Tools return measured numbers from AppleCiDEr's models and public catalogues. "
                                    "Cite them; do not invent values. For one object call <model>_triage first, then drill in with the other tools.")
    for t in OBJECT_TOOLS:
        _wrap(server, t)
    for name in names:
        M = registry.get(name)
        for t in M.tools:
            _wrap(server, t)
        def make_triage(M):
            def triage(obj_id: str, horizon_days: float = 100.0) -> dict:
                rep = M.triage(obj_id, horizon_days).model_dump(); rep["reading_guide"] = M.reading_guide; return _j(rep)
            triage.__name__ = f"{M.name}_triage"
            triage.__doc__ = f"Rule-based triage of one object with {M.name.upper()}: {M.description} Returns verdict (ordinary / needs_spectrum / anomaly_review / likely_stellar_or_agn / already_classified / insufficient_data), priority 0-3, evidence per tool, and the guide for reading the numbers. horizon_days limits the light curve to its first N days."
            return triage
        server.tool(name=f"{M.name}_triage")(make_triage(M))
        for fn in M.mcp_extra:
            server.tool(name=fn.__name__, description=fn.__doc__)(fn)
    def joint_triage(obj_id: str, horizon_days: float = 100.0) -> dict:
        """Joint FLARE/ASTRANet evidence with explicit missing modalities; no LLM or publishing."""
        from ..collaboration import collaborate
        return _j(collaborate(obj_id, model="joint", horizon_days=horizon_days).model_dump())
    server.tool(name="joint_triage")(joint_triage)

    def skyportal_joint_triage(obj_id: str, horizon_days: float = 100.0) -> dict:
        """Read a fresh SkyPortal photometry/spectra snapshot and jointly assess it; read-only."""
        from ..skyportal_connector import investigate
        return _j(investigate(obj_id, horizon_days=horizon_days).model_dump())
    server.tool(name="skyportal_joint_triage")(skyportal_joint_triage)

    from ..multimessenger import MULTIMESSENGER_TOOLS
    for mt in MULTIMESSENGER_TOOLS:
        _wrap(server, mt)

    def evidence_falsifier(
        report_dict: dict,
        channel: str = "rare_anomaly",
        kn_eval: dict | None = None,
        gcn_gw_dossier: dict | None = None,
        gcn_grb_constraints: dict | None = None,
        rare_score: dict | None = None,
        skymap_3d_eval: dict | None = None,
        archival_eval: dict | None = None,
        host_eval: dict | None = None,
        cross_modal_eval: dict | None = None,
    ) -> dict:
        """Apply evidence-gated falsifier and channel-specific follow-up recommendation without subjective downgrading."""
        from ..collaboration.falsifier import apply_evidence_gated_falsifier
        return _j(
            apply_evidence_gated_falsifier(
                report_dict,
                channel=channel,
                kn_eval=kn_eval,
                gcn_gw_dossier=gcn_gw_dossier,
                gcn_grb_constraints=gcn_grb_constraints,
                rare_score=rare_score,
                skymap_3d_eval=skymap_3d_eval,
                archival_eval=archival_eval,
                host_eval=host_eval,
                cross_modal_eval=cross_modal_eval,
            )
        )
    server.tool(name="evidence_falsifier")(evidence_falsifier)

    def score_zero_label_program(
        program_source: str,
        feature_rows: list[dict],
        ml_scores: list[float] | None = None,
    ) -> dict:
        """Execute an AST-sandboxed zero-label score(f) function and optionally rank-fuse with ML scores."""
        from ..zero_label import combine_ml_and_agent_ranks, run_scoring_program

        scores, err = run_scoring_program(program_source, feature_rows)
        out = {"scores": scores, "error": err}
        if scores is not None and ml_scores is not None:
            out["combined_ranks"] = combine_ml_and_agent_ranks(ml_scores, scores).tolist()
        return _j(out)

    server.tool(name="score_zero_label_program")(score_zero_label_program)

    def extract_intranight_features_tool(
        detections: list[list[float]],
        t_cut: float | None = None,
    ) -> dict:
        """Extract six strictly causal exposure-level intra-night features from (mjd, band, mag, magerr) detections."""
        from ..zero_label import extract_intranight_features

        return _j(extract_intranight_features(detections, t_cut=t_cut))

    server.tool(name="extract_intranight_features")(extract_intranight_features_tool)

    def verify_provenance_turn(
        known_candidates: list[str],
        proposed_updates: dict,
        batch_circulars: list[dict],
    ) -> dict:
        """Verify multi-messenger circular updates with closed candidate enumeration and verbatim >=10-char quote checks."""
        from ..multimessenger.provenance import ProvenanceGuard

        guard = ProvenanceGuard(set(known_candidates))
        clean, accepted, rejected = guard.validate_turn(proposed_updates, batch_circulars)
        return _j(
            {
                "clean": clean,
                "accepted": accepted,
                "rejected": rejected,
                "rejection_reasons": guard.rejection_reasons,
            }
        )

    server.tool(name="verify_provenance_turn")(verify_provenance_turn)

    def combine_specialist_consensus(
        snapshot_a: dict,
        snapshot_b: dict,
        mode: str = "union",
    ) -> dict:
        """Deterministically combine two specialist campaign snapshots, flagging direct confirm-vs-veto conflicts."""
        from ..multimessenger.supervisor import combine_specialist_snapshots

        return _j(combine_specialist_snapshots(snapshot_a, snapshot_b, mode=mode))

    server.tool(name="combine_specialist_consensus")(combine_specialist_consensus)
    return server


def _wrap(server, tool):
    """Expose a @beta_tool as an MCP tool with the same name, description and (typed) signature."""
    fn = tool.func if hasattr(tool, "func") else tool
    def call(**kwargs):
        return _j(tool.call(kwargs))
    call.__name__ = tool.name; call.__doc__ = tool.description
    import inspect
    call.__signature__ = inspect.signature(fn)
    server.tool(name=tool.name, description=tool.description)(call)


def main(transport: str = "stdio", port: int = 8765, host: str = "127.0.0.1", models=None):
    server = build(models)
    if transport == "stdio":
        server.run("stdio")
    else:
        server.settings.host, server.settings.port = host, port
        server.run(transport)
