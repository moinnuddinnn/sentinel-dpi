package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"
)

func TestDuplicateAndConflictingDelivery(t *testing.T) {
	pub, key, _ := ed25519.GenerateKey(rand.Reader)
	db, e := sql.Open("sqlite3", ":memory:")
	if e != nil {
		t.Fatal(e)
	}
	defer db.Close()
	_, e = db.Exec("CREATE TABLE checkpoints(epoch INTEGER PRIMARY KEY,root TEXT,previous TEXT,size INTEGER)")
	if e != nil {
		t.Fatal(e)
	}
	n := node{db: db, pin: pub}
	send := func(epoch int64, root, prev string) error {
		cp, _ := json.Marshal(checkpoint{"sentinel.checkpoint.v1", epoch, root, prev, 1})
		data, _ := json.Marshal(signedCheckpoint{string(cp), hex.EncodeToString(ed25519.Sign(key, cp))})
		return n.apply(data)
	}
	zero := strings.Repeat("0", 64)
	a := strings.Repeat("a", 64)
	b := strings.Repeat("b", 64)
	for i := 0; i < 2; i++ {
		if e = send(1, a, zero); e != nil {
			t.Fatal(e)
		}
	}
	if send(1, b, zero) == nil || send(3, b, a) == nil || send(2, b, zero) == nil {
		t.Fatal("conflicting or disordered checkpoint accepted")
	}
	if e = send(2, b, a); e != nil {
		t.Fatal(e)
	}
	var count int
	db.QueryRow("SELECT COUNT(*) FROM checkpoints").Scan(&count)
	if count != 2 {
		t.Fatal(count)
	}
}
