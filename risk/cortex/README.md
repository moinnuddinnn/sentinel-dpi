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
