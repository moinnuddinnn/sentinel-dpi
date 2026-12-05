// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// Per-batch commitments. No request-level or citizen fields.
contract AuditAnchor {
    address public immutable publisher;
    uint256 public lastEpoch;
    mapping(uint256 => bytes32) public roots;
    event Anchored(uint256 indexed epoch, bytes32 root, bytes32 previous, uint32 size);
    constructor() { publisher = msg.sender; }
    function anchor(uint256 epoch, bytes32 root, bytes32 previous, uint32 size) external {
        require(msg.sender == publisher, "publisher");
        require(epoch == lastEpoch + 1 && previous == roots[lastEpoch], "sequence");
        require(root != bytes32(0) && size > 0 && size <= 64, "batch");
        lastEpoch = epoch;
        roots[epoch] = root;
        emit Anchored(epoch, root, previous, size);
    }
}
