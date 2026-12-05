export interface Proof {
  body: string;
  signature: string;
  salt: string;
  index: number;
  path: [string, string][];
  checkpoint: string;
  checkpoint_signature: string;
}
export interface Witness {
  root: string;
  epoch: number;
  size: number;
  chain_root: string;
  block: number;
  pending?: boolean;
}
const enc = new TextEncoder();
function hex(s: string) {
  if (!/^(?:[0-9a-f]{2})+$/.test(s))
    throw Error("Invalid hexadecimal encoding");
  return Uint8Array.from(s.match(/../g)!, (h) => parseInt(h, 16));
}
function concat(...parts: Uint8Array[]) {
  const a = new Uint8Array(parts.reduce((n, x) => n + x.length, 0));
  let i = 0;
  for (const p of parts) {
    a.set(p, i);
    i += p.length;
  }
  return a;
}
async function digest(...parts: Uint8Array[]) {
  return new Uint8Array(
    await crypto.subtle.digest("SHA-256", concat(...parts)),
  );
}
function sides(size: number, index: number): string[] {
  if (size === 1) return [];
  const k = 2 ** Math.floor(Math.log2(size - 1));
  return index < k
    ? [...sides(k, index), "right"]
    : [...sides(size - k, index - k), "left"];
}
export async function verify(p: Proof, pin: string, w: Witness) {
  const pub = await crypto.subtle.importKey(
    "raw",
    hex(pin),
    { name: "Ed25519" },
    false,
    ["verify"],
  );
  for (const [msg, sig] of [
    [p.body, p.signature],
    [p.checkpoint, p.checkpoint_signature],
  ]) {
    if (
      !(await crypto.subtle.verify("Ed25519", pub, hex(sig), enc.encode(msg)))
    )
      throw Error("Signature mismatch");
  }
  const c = JSON.parse(p.checkpoint);
  if (
    c.type !== "sentinel.checkpoint.v1" ||
    c.root !== w.root ||
    c.epoch !== w.epoch ||
    c.size !== w.size
  )
    throw Error("Witness checkpoint mismatch");
  if (
    !Number.isInteger(p.index) ||
    p.index < 0 ||
    p.index >= c.size ||
    c.size > 64
  )
    throw Error("Invalid position");
  const dirs = sides(c.size, p.index);
  if (p.path.length !== dirs.length || hex(p.salt).length !== 32)
    throw Error("Invalid proof shape");
  const b = enc.encode(p.body),
    len = new Uint8Array(4);
  new DataView(len.buffer).setUint32(0, b.length);
  let h = await digest(
    Uint8Array.of(0),
    len,
    b,
    enc.encode(p.signature),
    hex(p.salt),
  );
  for (let i = 0; i < dirs.length; i++) {
    const [side, sibling] = p.path[i],
      v = hex(sibling);
    if (side !== dirs[i] || v.length !== 32) throw Error("Invalid sibling");
    h =
      side === "left"
        ? await digest(Uint8Array.of(1), v, h)
        : await digest(Uint8Array.of(1), h, v);
  }
  if (Array.from(h, (v) => v.toString(16).padStart(2, "0")).join("") !== w.root)
    throw Error("Merkle root mismatch");
  if (w.chain_root && w.chain_root !== w.root)
    throw Error("Local EVM anchor mismatch");
  return w.chain_root
    ? "Verified against the witness and EVM block " + w.block
    : "Verified against the institutional witness";
}
