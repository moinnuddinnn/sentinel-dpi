package main

import (
	"context"
	"crypto/ed25519"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/nats-io/nats.go"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"log"
	"net/http"
	"os"
	"sentinel.local/node/pb"
	"strconv"
	"strings"
	"time"
)

type checkpoint struct {
	Type     string `json:"type"`
	Epoch    int64  `json:"epoch"`
	Root     string `json:"root"`
	Previous string `json:"previous"`
	Size     int    `json:"size"`
}
type signedCheckpoint struct {
	Checkpoint string `json:"checkpoint"`
	Signature  string `json:"signature"`
}

func (n *node) apply(data []byte) error {
	var wire signedCheckpoint
	var cp checkpoint
	if json.Unmarshal(data, &wire) != nil || json.Unmarshal([]byte(wire.Checkpoint), &cp) != nil {
		return errors.New("invalid checkpoint")
	}
	s, e := hex.DecodeString(wire.Signature)
	if e != nil || !ed25519.Verify(n.pin, []byte(wire.Checkpoint), s) || cp.Type != "sentinel.checkpoint.v1" || cp.Epoch <= 0 || cp.Size < 1 || cp.Size > 64 {
		return errors.New("checkpoint authentication failed")
	}
	if b, e := hex.DecodeString(cp.Root); e != nil || len(b) != 32 {
		return errors.New("invalid root")
	}
	tx, e := n.db.Begin()
	if e != nil {
		return e
	}
	defer tx.Rollback()
	var prev string
	var oldParent string
	var oldSize int
	e = tx.QueryRow("SELECT root,previous,size FROM checkpoints WHERE epoch=?", cp.Epoch).Scan(&prev, &oldParent, &oldSize)
	if e == nil {
		if prev != cp.Root || oldParent != cp.Previous || oldSize != cp.Size {
			return errors.New("checkpoint conflict")
		}
		return tx.Commit()
	}
	if !errors.Is(e, sql.ErrNoRows) {
		return e
	}
	prev = strings.Repeat("0", 64)
	if cp.Epoch > 1 {
		if e = tx.QueryRow("SELECT root FROM checkpoints WHERE epoch=?", cp.Epoch-1).Scan(&prev); e != nil {
			return e
		}
	}
	if prev != cp.Previous {
		return errors.New("checkpoint predecessor mismatch")
	}
	_, e = tx.Exec("INSERT INTO checkpoints VALUES (?,?,?,?)", cp.Epoch, cp.Root, cp.Previous, cp.Size)
	if e != nil {
		return e
	}
	if e = tx.Commit(); e == nil {
		processed.Inc()
	}
	return e
}
func (n *node) syncLoop(ctx context.Context) {
	for ctx.Err() == nil {
		if e := n.stream(ctx); e != nil {
			log.Printf("checkpoint stream: %v", e)
		}
		time.Sleep(time.Second)
	}
}
func (n *node) stream(ctx context.Context) error {
	nc, e := nats.Connect(env("NATS_URL", "nats://127.0.0.1:4222"), nats.Token(os.Getenv("NATS_TOKEN")), nats.Timeout(2*time.Second))
	if e != nil {
		return e
	}
	defer nc.Close()
	js, e := nc.JetStream()
	if e != nil {
		return e
	}
	const subject = "sentinel.checkpoints"
	if _, e = js.StreamInfo("SENTINEL"); errors.Is(e, nats.ErrStreamNotFound) {
		_, e = js.AddStream(&nats.StreamConfig{Name: "SENTINEL", Subjects: []string{subject}, Storage: nats.FileStorage})
		if e != nil {
			return e
		}
	} else if e != nil {
		return e
	}
	sub, e := js.PullSubscribe(subject, "witness-"+n.id, nats.BindStream("SENTINEL"), nats.ManualAck(), nats.AckExplicit())
	if e != nil {
		return e
	}
	conn, e := grpc.NewClient(env("EVIDENCE_ADDR", "127.0.0.1:50052"), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if e != nil {
		return e
	}
	defer conn.Close()
	source := pb.NewEvidenceClient(conn)
	// Start from this node's committed cursor. Re-publication after a crash is safe.
	for ctx.Err() == nil {
		var epoch uint64
		if e = n.db.QueryRow("SELECT COALESCE(MAX(epoch),0) FROM checkpoints").Scan(&epoch); e != nil {
			return e
		}
		if n.id == "treasury" {
			deadline, cancel := context.WithTimeout(metadata.AppendToOutgoingContext(ctx, "authorization", os.Getenv("INTERNAL_TOKEN")), time.Second)
			batch, err := source.Next(deadline, &pb.Cursor{AfterEpoch: epoch})
			cancel()
			if err == nil && batch.Epoch != 0 {
				raw, _ := json.Marshal(signedCheckpoint{batch.Checkpoint, batch.Signature})
				_, err = js.Publish(subject, raw, nats.MsgId(fmt.Sprintf("checkpoint-%d-%s", batch.Epoch, batch.Root)))
				if err != nil {
					return err
				}
			}
		}
		messages, e := sub.Fetch(16, nats.MaxWait(450*time.Millisecond))
		if e == nats.ErrTimeout {
			continue
		}
		if e != nil {
			return e
		}
		for _, m := range messages {
			if e = n.apply(m.Data); e != nil {
				_ = m.NakWithDelay(time.Second)
				return e
			}
			if e = m.AckSync(); e != nil {
				return e
			}
		}
	}
	return nil
}
func (n *node) checkpoint(w http.ResponseWriter, r *http.Request) {
	if n.role(r) == "" {
		fail(w, 401, "sign_in_required")
		return
	}
	epoch, e := strconv.ParseInt(r.URL.Query().Get("epoch"), 10, 64)
	if e != nil || epoch < 1 {
		fail(w, 400, "invalid_epoch")
		return
	}
	var root string
	var size int
	e = n.db.QueryRow("SELECT root,size FROM checkpoints WHERE epoch=?", epoch).Scan(&root, &size)
	if errors.Is(e, sql.ErrNoRows) {
		respond(w, 200, map[string]bool{"pending": true})
		return
	}
	if e != nil {
		fail(w, 503, "witness_unavailable")
		return
	}
	var chain string
	var block int64
	e = n.db.QueryRow("SELECT root,block FROM anchors WHERE epoch=?", epoch).Scan(&chain, &block)
	if e != nil && !errors.Is(e, sql.ErrNoRows) {
		fail(w, 503, "index_unavailable")
		return
	}
	respond(w, 200, map[string]any{"epoch": epoch, "root": root, "size": size, "chain_root": chain, "block": block, "institution": n.id})
}
