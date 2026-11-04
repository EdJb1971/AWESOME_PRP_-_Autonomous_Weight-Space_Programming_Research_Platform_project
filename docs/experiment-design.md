# Experiment architecture: research direction

**Status: research direction, updated 2026-11-05.** This document records design constraints, not an implemented generic experiment API. The implemented boundary is Slice 3.3: registry, private group metadata, independent versioned evaluation, bounded conversations, numeric reports and verified caching are available; isolated single-patch controls and exploratory statistical decisions are implemented; automatic off-target gates, experiment specifications, stacked-candidate controls and search remain planned. [ROADMAP.md](../ROADMAP.md) owns slice order and acceptance criteria. Next is 3.4. No completed milestone is reopened.

## Purpose

Let researchers ask new questions using common state, intervention and measurement machinery. Knowledge renaming, concept swapping, selective removal, consistency studies and model forensics are motivating investigations, not guaranteed capabilities or special-purpose engines. Analysis without editing is equally valid.

## Boundaries

| Concern | Responsibility | Owning slices |
|---|---|---|
| Dataset | Versioned records, hashes, split/exposure policy, bounded related-example metadata; later bounded conversation records | 3.1, 3.2, 3.5 |
| Evaluation protocol | Desired changes, preservation requirements, metrics/direction, controls, decision rules, prompt/generation settings and independent sampling unit | 3.2–3.4 |
| Experiment specification | Hypothesis, protocol reference, verified state references, method/configuration, constraints, evidence/approval policy, seeds and resource budgets | 4.2, enforcement in 6.2/7.1 |
| Modification method | Propose a supported candidate patch; use existing preview/apply/revert/verification machinery; cannot define its own hidden evaluator or bypass policy | 4.1, 6.3, 9.x |
| Analysis | Read weights/activations and compare observations without requiring a patch; declare model/adapter compatibility | Existing inspection/tracing, 9.7 |
| Execution and evidence | Same services for UI/REST/tools; actual state identities, environment, costs, failures and trial selection recorded in the DAG | 4.1–4.3, 6.x |

These are responsibilities, not instructions to create six new frameworks. Reuse current services and typed contracts. Introduce only fields required by the implementing slice; reject unsupported versions and operations. Do not add arbitrary executable formulas, dynamic code loading or a workflow language.

The first protocol can be small: desired change plus preservation dataset references, supported metrics and declared direction/thresholds. Version it and hash its canonical contents. In 4.2, reference it from the larger experiment specification instead of building a competing evaluation configuration.

## State identity and external checkpoints

Use the existing logical `state_id` and measured parameter `content_digest` together. An independently loaded checkpoint is a new base; its earlier edit history can be unknown. Do not invent patch manifests to explain it. Record tokenizer/config/environment identities separately: equal parameter bytes alone do not establish equal model behaviour.

Distinguish measured contents, claimed provenance and authenticated reference provenance. Existing checksums are integrity mechanisms, not signatures or evidence that an alleged original is trustworthy. Known WeightForge journals support exact replay; imported model contents do not reconstruct a lost history.

Checkpoint comparison checks architecture, tensor names/shapes/dtypes, aliases, tokenizer and configuration. Report structural differences before numerical deltas. Parameter-coordinate comparisons require compatible mappings. Comparing different architectures normally means applying equivalent behavioural protocols, not subtracting unrelated matrices.

Selective restoration copies explicitly selected values from a compatible reference through ordinary reversible patches. Validate projected budgets and preserve before/after values and reference identity. No baseline is overwritten. A related reference supports a new intervention, not proof that an unknown original was recovered.

## Evaluation and scientific claims

- Methods produce candidates; the independent engine measures states. Analysis-only and baseline-only protocols are supported.
- Target improvement, association suppression, preservation and descriptive comparison have different decision semantics. Missing required measurements yield inconclusive outcomes. Passing controls supports only the declared, measured claim.
- Related questions and conversation turns are not independent observations. Preserve group IDs, ordered history, reset/truncation rules and per-group/turn evidence. Use group-aware splitting and resampling. Hold out novel groups and record challenges/contradictions rather than reporting only favourable answers.
- Freeze confirmatory protocols before final evaluation. Record all candidate attempts, adaptive feedback, selection rules and multiple-comparison treatment. Learning directions/probes or choosing edits on held-out targets contaminates the claim even if labels were never returned by an endpoint.
- Cache keys include both state identities, dataset and protocol identities, actual prompt/generation configuration, tokenizer/config, seed, environment and implementation version. Failures and partial runs remain failures/partial runs.
- Report changed answers as behaviour. Representation claims require appropriate internal and causal evidence. Failure to retrieve is not proof of erased information. Finite preservation tests cannot establish that everything else is unchanged. Norm/size measures editing cost, not semantic significance.
- Comparing weights does not reveal intent. No-reference investigations must report their evidence limits; reliable universal tampering detection is not a promised feature.

## Evidence, reproducibility and human operation

The experiment archive retains successful, negative, inconclusive, failed and unsupported trials. The verified-artifact catalog is a filtered publication surface with explicit objective/control/preservation requirements. Archive import cannot confer verification. Reports retain model and dataset identities, protocol/method versions, environment, seeds, costs, status and limitations; missing provenance is explicit.

Apply equivalent specifications across supported models, methods, entity pairs and seeds. A small bounded matrix should work without model-specific research workflows. Do not silently substitute unsupported adapters or methods. Real scheduling, cancellation and aggregate resource admission belong to their existing 6.x/7.x slices.

Human-directed and supervised-agent paths use the same services. Before autonomous search ships, review untrusted instructions, approval and budget bypass, destructive changes, deceptive objectives, weakening safeguards and publication boundaries. Approvals refer to concrete operations and states, not an unlimited research objective. Local export does not authorize external publication. Preserve immutable source checkpoints, transparent derived-model provenance and failed-attempt evidence. These controls limit particular risks; they do not eliminate misuse.

## Delivery sequence and open questions

1. **3.1:** safe registry and validated related-example metadata. Keep free-form metadata server-side; public held-out projections use an explicit field allowlist and opaque IDs. No conversation executor yet.
2. **3.2–3.5:** versioned independent protocol, bounded conversational evaluation, objective-specific decisions, preservation panels and contamination/exposure controls.
3. **4.x–5.x:** typed specification/DAG, complete experiment archive, verified artifacts, equivalent experiment matrices and editable authoring/evidence views.
4. **6.x–7.x:** supervised execution, enforceable approvals/search budgets and resource admission.
5. **9.x:** advanced methods plus explicit external-checkpoint comparison/restoration in 9.7. Existing R1 replay remains available before that slice.

Whether coherent concept swaps are achievable, how broadly a rename generalises, whether apparently removed knowledge remains recoverable, and whether observed differences have an identifiable causal mechanism remain empirical questions. The platform must make unsuccessful answers useful. It must not make success on those questions a software acceptance criterion.
