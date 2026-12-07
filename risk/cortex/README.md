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
