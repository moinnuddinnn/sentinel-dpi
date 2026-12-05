use sha2::{Digest, Sha256};
pub type Hash = [u8; 32];
pub fn leaf(body: &str, sig: &str, salt: &[u8; 32]) -> Hash {
    let mut h = Sha256::new();
    h.update([0]);
    h.update((body.len() as u32).to_be_bytes());
    h.update(body.as_bytes());
    h.update(sig.as_bytes());
    h.update(salt);
    h.finalize().into()
}
pub fn branch(left: Hash, right: Hash) -> Hash {
    let mut h = Sha256::new();
    h.update([1]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}
pub fn root(leaves: &[Hash]) -> Hash {
    assert!(!leaves.is_empty());
    if leaves.len() == 1 {
        return leaves[0];
    }
    let split = leaves.len().next_power_of_two() / 2;
    branch(root(&leaves[..split]), root(&leaves[split..]))
}
pub fn path(leaves: &[Hash], index: usize) -> Vec<(&'static str, String)> {
    if leaves.len() == 1 {
        return vec![];
    }
    let k = leaves.len().next_power_of_two() / 2;
    if index < k {
        let mut p = path(&leaves[..k], index);
        p.push(("right", hex::encode(root(&leaves[k..]))));
        p
    } else {
        let mut p = path(&leaves[k..], index - k);
        p.push(("left", hex::encode(root(&leaves[..k]))));
        p
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_trees_verify_every_position() {
        for n in 1..20 {
            let leaves: Vec<Hash> = (0..n)
                .map(|i| leaf("signed", "receipt", &[i; 32]))
                .collect();
            for i in 0..n as usize {
                let mut h = leaves[i];
                for (side, s) in path(&leaves, i) {
                    let other = hex::decode(s).unwrap().try_into().unwrap();
                    h = if side == "left" {
                        branch(other, h)
                    } else {
                        branch(h, other)
                    };
                }
                assert_eq!(root(&leaves), h);
            }
        }
    }
}
