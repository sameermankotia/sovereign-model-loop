"""Recursive Sovereign Loop (RSL) — Section 8.

An RSL is an SML (Definition 3.1) in which the agentic Intervenor
component is a locally running, frozen language model rather than a
remote agentic CLI, closing the last network dependency (P5,
Sovereignty). This subpackage implements the parts of the RSL that are
architecture, not model weights:

  * ``schema``  — the closed typed-patch schema Sigma (Section 8.3) and
    the confirmation/magnitude/cumulative bounds of Section 3.2 & 11
    that bound what an autonomous write is allowed to do.
  * ``teacher`` — the three-phase monitor/diagnose/intervene protocol
    (Algorithm 3), parameterized over a pluggable "propose a patch"
    callable so it can be driven by a real local LLM, a scripted policy,
    or (as shipped here) the deterministic failure-mode -> intervention
    map of Section 4.3, which is exactly what Table 7 evaluates as the
    zero-parameter baseline the learned teacher must beat.
"""
