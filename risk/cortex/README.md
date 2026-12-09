# SENTINEL CORTEX

Advanced graph neural intelligence subsystem for SENTINEL DPI.

## Architecture

- Explicit heterogeneous graph representation
- Eight node types
- Twenty directed relationship types
- Type-specific feature projections
- Two heterogeneous graph transformer layers
- Four attention heads
- Residual connections and layer normalization
- Neural risk prediction head

## Environment

Python 3.12
PyTorch 2.8.0 CPU
PyTorch Geometric 2.7.0

## Testing

From the repository root:

    .venv-cortex/bin/python -m pytest risk/cortex/tests/ -v

## Research Status

The current implementation demonstrates graph construction,
neural forward propagation, differentiation and parameter updates.

The synthetic smoke-test graph is not a cybersecurity benchmark.

The original NumPy classifier remains the active runtime model.

Future development will introduce realistic relational datasets,
temporal modeling, multi-task learning, calibration, explainability
and authenticated runtime integration.

## Event-Driven Graph Construction

CORTEX now constructs heterogeneous graph snapshots
from validated DPI interaction events.

Implemented capabilities:

- Typed entity identification
- Relationship extraction
- Historical behavioral features
- Deduplicated graph edges
- Chronological snapshot construction
- Future-event exclusion
- Target-specific neural inference

For events with identical timestamps, input order
determines observation order.

Graph relationships represent observed interactions,
not independently verified authorization evidence.

Mandatory authorization remains the responsibility
of the existing security gateway.

## Demonstration

    .venv-cortex/bin/python -m risk.cortex.examples.graph_demo

## Limitations

The snapshot builder currently operates offline.
It reconstructs each snapshot from its event prefix.
Incremental processing and bounded history windows
are future scalability improvements.

The HGT model remains untrained on realistic threat
datasets. Its demonstration scores are illustrative.

The original NumPy model remains the active runtime
risk assessment engine.

## SENTINEL ADVERSARY

ADVERSARY is a reproducible synthetic cybersecurity
simulation framework for SENTINEL CORTEX.

It implements:

- Persistent synthetic citizens and credentials.
- Personal and legitimate shared devices.
- Institutional preferences.
- Chronological interaction streams.
- Coordinated fraud campaigns.
- Credential misuse campaigns.
- Institutional collusion campaigns.
- Configurable attack prevalence.
- Separate ground-truth threat labels.
- JSONL dataset export.

Generate a dataset:

    .venv-cortex/bin/python -m risk.cortex.data.export \
        --seed 42 \
        --events 240 \
        --campaigns 12

Each campaign contains three synthetic malicious events
interleaved with legitimate interactions.

Observable events and ground-truth labels are stored
separately to reduce target leakage.

The simulator generates hypothetical relational threat
patterns. It does not reproduce real criminal operations
or establish real-world detection accuracy.

Campaign labels represent injected simulation scenarios,
not legally established fraud or institutional misconduct.

The current dataset is intended for experimental model
development. Temporal splits, entity-disjoint evaluation,
external benchmarks and scalability improvements remain
future work.

## SENTINEL EMPIRIA

EMPIRIA provides the dataset engineering and evaluation
foundation for CORTEX neural learning.

Implemented components:

- Validated JSONL dataset loading.
- Chronological event-label alignment.
- Campaign-aware temporal partitioning.
- Independent synthetic population evaluation.
- Bounded causal graph history.
- On-demand PyTorch graph datasets.
- Heterogeneous graph batching.
- Target-request-specific neural outputs.
- Class-weighted binary cross-entropy.

### Evaluation protocols

Temporal evaluation measures generalization to future
interactions in the same synthetic population.

Independent-population evaluation measures generalization
across separately generated synthetic populations.

Attack campaign target labels never cross temporal
partition boundaries. Historical observations may enter
later snapshots without exposing their ground-truth labels.

### Resource configuration

The initial CPU configuration uses:

- Maximum history: 64 events per graph.
- Batch size: 4.
- DataLoader workers: 0.
- PyTorch computational threads: 2.

### Demonstration

    .venv-cortex/bin/python -m risk.cortex.examples.dataset_demo

### Research limitations

The simulator remains synthetic.

Independent populations do not constitute real-world
cross-national validation.

The bounded graph builder reconstructs snapshots on demand.
Incremental temporal state remains future work.

Class weighting does not guarantee calibrated probabilities.
Validation-based calibration and comparative experiments
will be introduced during neural training.

## CORTEX Neural Learning

CORTEX implements five comparative learning architectures:

- Logistic regression over pooled neighborhood features.
- Multilayer Perceptron.
- GraphSAGE.
- Relational Graph Convolutional Network.
- Heterogeneous Graph Transformer.

All architectures use the same causal graph datasets
and evaluation partitions.

### Training

The training engine supports:

- AdamW optimization.
- Class-weighted binary cross-entropy.
- Gradient clipping.
- Validation-based early stopping.
- Best-weight restoration.
- Trusted local model checkpointing.

### Evaluation

Average precision is the primary model-selection metric.

Additional metrics include ROC-AUC, precision, recall,
F1, Brier score, false-positive rate and review rate.

Calibration and review thresholds are fitted using
validation data only.

The experiment's review threshold uses strict greater-than
comparison and is separate from the deployed gateway policy.

### Benchmark

    .venv-cortex/bin/python -m risk.cortex.training.benchmark \
        --model all \
        --protocol temporal \
        --epochs 20

### Research limitations

Current experiments use small synthetic datasets.
Results do not establish real-world detection accuracy.

The simulator's campaign scheduling and threat definitions
may introduce artificial correlations.

The model architectures differ in parameter count and
inductive bias. Comparisons are initial controlled
experiments rather than a complete hyperparameter study.

Further evaluation requires additional simulation seeds,
stronger threat scenarios and external benchmarks.

The original NumPy classifier remains the deployed
runtime model. CORTEX checkpoints are research artifacts.

## SENTINEL CHRONOS

CHRONOS extends heterogeneous graph learning with
persistent recurrent entity memory.

### Architecture

- Heterogeneous Graph Transformer encoder.
- Explicit typed entity references.
- Elapsed-time feature encoding.
- GRU-based entity memory.
- Request and entity memory fusion.
- Neural risk classification.

### Training

CHRONOS processes events chronologically.

Entity memory persists across training chunks, while
gradient history is truncated using TBPTT.

Memory is reset at the beginning of each epoch and
each independent evaluation stream.

Validation and test evaluation replay earlier
observable events using fixed trained parameters.
Historical ground-truth labels do not update memory.

### Controlled ablation

CHRONOS-RESET resets previous entity memory for every event.

CHRONOS-MEMORY retains entity memory across events.

Both variants use the same architecture and initial
parameter seed.

### Benchmark

    .venv-cortex/bin/python \
        -m risk.cortex.training.temporal_benchmark \
        --protocol temporal \
        --epochs 10

### Limitations

CHRONOS is an experimental recurrent graph architecture,
not a complete implementation of the Temporal Graph
Networks research framework.

The bounded graph snapshots are reconstructed offline.
Entity memory currently grows with observed entities.
Production memory retention and eviction are not implemented.

The synthetic benchmark cannot establish real-world
cybersecurity effectiveness.

The original NumPy classifier remains the active
security gateway inference model.

## Multi-Task Temporal Intelligence

CORTEX supports joint learning through:

- Binary malicious-event classification.
- Multiclass threat classification.
- Self-supervised citizen-device link prediction.
- Relational surprise estimation.
- Predictive entropy estimation.
- Calibrated advisory risk predictions.

The auxiliary link decoder predicts relationships using
entity memory from before the current observation.

Unknown citizens or devices are excluded from the
link objective until sufficient history exists.

The joint training objective combines binary risk,
threat classification and relational cross-entropy.

### Controlled ablation

Three configurations are evaluated:

- Binary-only supervision.
- Binary risk plus threat classification.
- Full multi-task supervision.

All configurations share the same architecture and
initial parameter seed.

### Benchmark

    .venv-cortex/bin/python \
        -m risk.cortex.training.multitask_benchmark \
        --protocol independent \
        --seed 107 \
        --epochs 10

### Limitations

Predictive entropy measures ambiguity rather than
guaranteed epistemic uncertainty.

The auxiliary threat probabilities are not independently
calibrated.

Relational surprise measures unexpected relationships,
not proven malicious activity.

The link decoder enumerates previously observed devices.
Scalable candidate sampling remains future work.

Risk and uncertainty flags are separate experimental
advisory signals, not authorization decisions.

The original runtime neural engine remains unchanged.

## SENTINEL PRISM

PRISM provides explainability for temporal heterogeneous
graph neural intelligence.

### Explanation methods

- Integrated Gradients over graph node features.
- Paired forward and reverse relationship ablation.
- Individual entity feature occlusion.
- Recurrent entity memory ablation.
- Historical observation counterfactual replay.
- Matched-size relationship deletion evaluation.

### Safety and isolation

Explanation generation does not update the original
graph or recurrent entity memory.

The explanations measure changes in the uncalibrated
binary risk logit.

Entity explanations use local graph indices rather
than exporting raw entity identifiers.

Predictions and explanations remain advisory.

### Demonstration

    .venv-cortex/bin/python -m risk.cortex.examples.prism_demo

### Visualization

    .venv-cortex/bin/python \
        -m risk.cortex.explainability.visualize \
        experiments/prism/explanation.json

### Research limitations

Integrated Gradients depends on the selected baseline
and numerical integration resolution.

Structural perturbation does not recompute all derived
node features and may create out-of-distribution graphs.

Historical deletion replay evaluates selected recent
observations, not all possible historical alternatives.

Deletion fidelity is an experimental sensitivity measure,
not proof of real-world causal relationships.

Explanations do not establish fraud, institutional
misconduct or legal responsibility.

PRISM is intended for authorized research and human
review, not automated denial of public services.

## NEXUS Durable Delivery

NEXUS extends the original best-effort shadow integration
with persistent observation delivery.

### Rust transactional outbox

Eligible synthetic observations are inserted into a
SQLite outbox before the authorization transaction commits.

A background worker delivers committed observations
in ascending sequence order.

Unacknowledged observations remain pending and are retried.

Verified acknowledgments are persisted in the outbox.

### Python observation journal

CORTEX stores serialized requests and assessments in
a model-isolated SQLite journal.

Repeated identical observations return the previously
committed assessment.

Conflicting observations are rejected.

Recurrent memory is reconstructed from the latest
bounded memory epoch after service restart.

### Model isolation

Observation streams are bound to checkpoint SHA-256
digests. Observations are not automatically reassigned
to another model version.

Pseudonyms remain stable within the same provisioned
synthetic federation across ordinary service restarts.

### Limitations

The gateway outbox is limited to 4096 retained rows.

When the limit is reached, new shadow observations may
be skipped without deliberately changing authorization.

Administrative retention, dead-letter handling and
model migration are not yet implemented.

A permanently invalid pending observation can block
later observations in its model stream.

The neural journal requires restart after a persistence
failure that may have advanced in-memory state.

The outbox shares the authorization database and
therefore does not isolate all underlying storage failures.

Journal storage is local and unencrypted.

Checkpoint digest pinning is not signed model approval.

This is an experimental synthetic federation, not a
production citizen surveillance or authorization system.
