use criterion::{Criterion, criterion_group, criterion_main};
use sentinel_gateway::merkle::{leaf, root};
fn batches(c: &mut Criterion) {
    let leaves: Vec<_> = (0..64)
        .map(|i| leaf("receipt", "signature", &[i; 32]))
        .collect();
    c.bench_function("64-receipt Merkle root", |b| {
        b.iter(|| root(std::hint::black_box(&leaves)))
    });
}
criterion_group!(benches, batches);
criterion_main!(benches);
