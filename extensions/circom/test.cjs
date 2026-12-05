const assert = require("node:assert/strict");
const fs = require("node:fs");
const { buildPoseidon } = require("circomlibjs");
const makeWitness = require("./build/eligibility_js/witness_calculator.js");
(async () => {
  const p = await buildPoseidon();
  const h = (...x) => p.F.toString(p(x));
  const w = await makeWitness(
    fs.readFileSync("build/eligibility_js/eligibility.wasm"),
  );
  const secret = 123456,
    birth = 10000,
    expires = 24000;
  const cred = h(101, secret, birth, 1, expires);
  const tree = (v) => [0, 0, 0].reduce((leaf, s) => h(leaf, s), v);
  const input = {
    secret,
    birth,
    enrolled: 1,
    expires,
    challenge: 45,
    audience: 12,
    purpose: 2,
    day: 21000,
    birthCutoff: 14425,
    issuerRoot: tree(cred),
    statusRoot: tree(h(102, cred, 1)),
    right: [0, 0, 0],
    issuerPath: [0, 0, 0],
    statusPath: [0, 0, 0],
  };
  const original = await w.calculateWitness(input, true);
  for (const change of [
    { birth: 15000 },
    { day: 25000 },
    { enrolled: 0 },
    { statusRoot: tree(h(102, cred, 0)) },
    { issuerRoot: 0 },
    { secret: 9 },
  ]) {
    await assert.rejects(() =>
      w.calculateWitness({ ...input, ...change }, true),
    );
  }
  for (const change of [{ challenge: 46 }, { audience: 13 }, { purpose: 3 }]) {
    const next = await w.calculateWitness({ ...input, ...change }, true);
    assert.notEqual(original[1].toString(), next[1].toString());
  }
  console.log(
    "Eligible witness accepted; forged, expired and inactive inputs rejected; context changes bind the tag.",
  );
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
