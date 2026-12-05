package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"github.com/ethereum/go-ethereum"
	"github.com/ethereum/go-ethereum/common"
	"github.com/ethereum/go-ethereum/crypto"
	"github.com/ethereum/go-ethereum/ethclient"
	"log"
	"math/big"
	"os"
	"time"
)

func (n *node) indexLoop(ctx context.Context) {
	for ctx.Err() == nil {
		t, cancel := context.WithTimeout(ctx, 5*time.Second)
		if e := n.index(t); e != nil {
			log.Printf("chain index: %v", e)
		}
		cancel()
		time.Sleep(2 * time.Second)
	}
}
func (n *node) index(ctx context.Context) error {
	rpc, e := ethclient.DialContext(ctx, os.Getenv("EVM_RPC"))
	if e != nil {
		return e
	}
	defer rpc.Close()
	address := os.Getenv("ANCHOR_ADDRESS")
	if !common.IsHexAddress(address) {
		return errors.New("invalid contract address")
	}
	head, e := rpc.HeaderByNumber(ctx, nil)
	if e != nil {
		return e
	}
	tx, e := n.db.BeginTx(ctx, nil)
	if e != nil {
		return e
	}
	defer tx.Rollback()
	var height int64
	var hash string
	e = tx.QueryRow("SELECT height,hash FROM chain_cursor WHERE id=1").Scan(&height, &hash)
	if errors.Is(e, sql.ErrNoRows) {
		height = -1
	} else if e != nil {
		return e
	}
	if height >= 0 {
		var valid bool
		if height <= head.Number.Int64() {
			old, err := rpc.HeaderByNumber(ctx, big.NewInt(height))
			if err != nil {
				return err
			}
			valid = old.Hash().Hex() == hash
		}
		if !valid {
			if _, e = tx.Exec("DELETE FROM anchors"); e != nil {
				return e
			}
			height = -1
		}
	}
	if height == head.Number.Int64() {
		return tx.Commit()
	}
	end := min(height+1000, head.Number.Int64())
	tip, e := rpc.HeaderByNumber(ctx, big.NewInt(end))
	if e != nil {
		return e
	}
	logs, e := rpc.FilterLogs(ctx, ethereum.FilterQuery{FromBlock: big.NewInt(height + 1), ToBlock: big.NewInt(end), Addresses: []common.Address{common.HexToAddress(address)},
		Topics: [][]common.Hash{{crypto.Keccak256Hash([]byte("Anchored(uint256,bytes32,bytes32,uint32)"))}}})
	if e != nil {
		return e
	}
	for _, item := range logs {
		if len(item.Topics) != 2 || len(item.Data) != 96 {
			return errors.New("malformed anchor event")
		}
		_, e = tx.Exec("INSERT INTO anchors VALUES (?,?,?)", item.Topics[1].Big().Int64(), fmt.Sprintf("%x", item.Data[:32]), item.BlockNumber)
		if e != nil {
			return e
		}
	}
	_, e = tx.Exec("INSERT OR REPLACE INTO chain_cursor VALUES (1,?,?)", end, tip.Hash().Hex())
	if e != nil {
		return e
	}
	return tx.Commit()
}
