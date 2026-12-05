pragma circom 2.1.6;
include "circomlib/circuits/poseidon.circom";
include "circomlib/circuits/comparators.circom";
include "circomlib/circuits/bitify.circom";

template Member(depth) {
    signal input leaf;
    signal input sibling[depth];
    signal input right[depth];
    signal output root;
    signal levels[depth+1];
    signal swap[depth];
    component h[depth];
    levels[0] <== leaf;
    for (var j=0; j<depth; j++) {
        right[j] * (right[j]-1) === 0;
        swap[j] <== right[j] * (sibling[j]-levels[j]);
        h[j] = Poseidon(2);
        h[j].inputs[0] <== levels[j]+swap[j];
        h[j].inputs[1] <== sibling[j]-swap[j];
        levels[j+1] <== h[j].out;
    }
    root <== levels[depth];
}

// The verifier supplies authenticated issuer/status roots, UTC day and a calendar-derived cutoff.
// Both registries use the same credential slot. All day numbers are nonnegative 32-bit integers.
template Eligibility(depth) {
    signal input issuerRoot; signal input statusRoot; signal input challenge;
    signal input audience; signal input purpose; signal input day; signal input birthCutoff;
    signal input secret; signal input birth; signal input enrolled; signal input expires;
    signal input issuerPath[depth]; signal input statusPath[depth]; signal input right[depth];
    signal output presentationTag;
    component bounds[4];
    bounds[0]=Num2Bits(32);bounds[0].in <== birth;
    bounds[1]=Num2Bits(32);bounds[1].in <== expires;
    bounds[2]=Num2Bits(32);bounds[2].in <== day;
    bounds[3]=Num2Bits(32);bounds[3].in <== birthCutoff;
    enrolled === 1;
    component age=LessEqThan(32);age.in[0] <== birth;age.in[1] <== birthCutoff;age.out === 1;
    component expiry=LessEqThan(32);expiry.in[0] <== day;expiry.in[1] <== expires;expiry.out === 1;
    component credential=Poseidon(5);
    credential.inputs[0] <== 101;credential.inputs[1] <== secret;credential.inputs[2] <== birth;
    credential.inputs[3] <== enrolled;credential.inputs[4] <== expires;
    component active=Poseidon(3);
    active.inputs[0] <== 102;active.inputs[1] <== credential.out;active.inputs[2] <== 1;
    component issuance=Member(depth);component status=Member(depth);
    issuance.leaf <== credential.out;status.leaf <== active.out;
    for(var j=0;j<depth;j++){
        issuance.sibling[j] <== issuerPath[j];status.sibling[j] <== statusPath[j];
        issuance.right[j] <== right[j];status.right[j] <== right[j];
    }
    issuance.root === issuerRoot;status.root === statusRoot;
    component binding=Poseidon(7);
    binding.inputs[0] <== 103;binding.inputs[1] <== secret;binding.inputs[2] <== challenge;
    binding.inputs[3] <== audience;binding.inputs[4] <== purpose;binding.inputs[5] <== day;
    binding.inputs[6] <== birthCutoff;
    presentationTag <== binding.out;
}
component main {public [issuerRoot,statusRoot,challenge,audience,purpose,day,birthCutoff]} = Eligibility(3);

