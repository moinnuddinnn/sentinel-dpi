package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/subtle"
	"crypto/tls"
	"crypto/x509"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"time"

	_ "github.com/mattn/go-sqlite3"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/spf13/cobra"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/exporters/stdout/stdouttrace"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

type session struct {
	Role  string
	Until time.Time
}
type node struct {
	id, state, gateway, cookie string
	client                     *http.Client
	keys                       map[string]ed25519.PrivateKey
	pin                        ed25519.PublicKey
	db                         *sql.DB
	mu                         sync.Mutex
	sessions                   map[string]session
}

var processed = prometheus.NewCounter(prometheus.CounterOpts{Name: "sentinel_checkpoints_processed_total", Help: "Unique checkpoints committed to this node."})
var requests = prometheus.NewCounterVec(prometheus.CounterOpts{Name: "sentinel_gateway_commands_total", Help: "Gateway commands by studio role."}, []string{"role"})

func env(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}
func random(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)
}
func respond(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
func fail(w http.ResponseWriter, status int, s string) {
	respond(w, status, map[string]string{"error": s})
}
func (n *node) actor(role string) string {
	switch role {
	case "operator":
		return n.id
	case "wallet":
		return "pair-17"
	case "auditor":
		return "auditor"
	}
	return ""
}
func (n *node) role(r *http.Request) string {
	cookie, e := r.Cookie(n.cookie)
	if e != nil {
		return ""
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	s := n.sessions[cookie.Value]
	if !s.Until.After(time.Now()) {
		delete(n.sessions, cookie.Value)
		return ""
	}
	return s.Role
}
func (n *node) login(w http.ResponseWriter, r *http.Request) {
	var in struct{ Role, Password string }
	if json.NewDecoder(r.Body).Decode(&in) != nil || n.keys[n.actor(in.Role)] == nil {
		fail(w, 401, "invalid_login")
		return
	}
	name := strings.ToUpper(in.Role) + "_PASSWORD"
	if n.id == "clinic" {
		name = "CLINIC_OPERATOR_PASSWORD"
	}
	expected := os.Getenv(name)
	if expected == "" || subtle.ConstantTimeCompare([]byte(expected), []byte(in.Password)) != 1 {
		fail(w, 401, "invalid_login")
		return
	}
	id := random(32)
	n.mu.Lock()
	for k, s := range n.sessions {
		if time.Now().After(s.Until) {
			delete(n.sessions, k)
		}
	}
	if len(n.sessions) >= 256 {
		n.mu.Unlock()
		fail(w, 429, "session_capacity")
		return
	}
	n.sessions[id] = session{in.Role, time.Now().Add(30 * time.Minute)}
	n.mu.Unlock()
	http.SetCookie(w, &http.Cookie{Name: n.cookie, Value: id, Path: "/", SameSite: http.SameSiteStrictMode, HttpOnly: true, Secure: r.TLS != nil, MaxAge: 1800})
	respond(w, 200, map[string]string{"role": in.Role})
}
func (n *node) action(w http.ResponseWriter, r *http.Request) {
	role := n.role(r)
	if role == "" {
		fail(w, 401, "sign_in_required")
		return
	}
	var in struct {
		Kind string          `json:"kind"`
		Data json.RawMessage `json:"data"`
	}
	if json.NewDecoder(r.Body).Decode(&in) != nil || len(in.Data) == 0 {
		fail(w, 400, "invalid_command")
		return
	}
	allowed := in.Kind == "status" || in.Kind == "proof" || (role == "operator" && (in.Kind == "authorize" || in.Kind == "reassess" || in.Kind == "consume")) || (role == "wallet" && (in.Kind == "grant" || in.Kind == "revoke" || in.Kind == "appeal"))
	if !allowed {
		fail(w, 403, "role_forbidden")
		return
	}
	ctx, span := otel.Tracer("sentinel.node").Start(r.Context(), "gateway."+in.Kind)
	defer span.End()
	actor := n.actor(role)
	body, _ := json.Marshal(map[string]any{"actor": actor, "kind": in.Kind, "aud": "sentinel-local-v1", "at": time.Now().Unix(), "nonce": random(16), "data": in.Data})
	sig := ed25519.Sign(n.keys[actor], body)
	envelope, _ := json.Marshal(map[string]string{"payload": string(body), "signature": hex.EncodeToString(sig)})
	req, e := http.NewRequestWithContext(ctx, "POST", n.gateway+"/v1/command", bytes.NewReader(envelope))
	if e != nil {
		fail(w, 503, "gateway_unavailable")
		return
	}
	req.Header.Set("Content-Type", "application/json")
	res, e := n.client.Do(req)
	if e != nil {
		fail(w, 503, "gateway_unavailable")
		return
	}
	defer res.Body.Close()
	requests.WithLabelValues(role).Inc()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(res.StatusCode)
	_, _ = io.Copy(w, io.LimitReader(res.Body, 1<<20))
}
func (n *node) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/login", n.login)
	mux.HandleFunc("POST /api/logout", func(w http.ResponseWriter, r *http.Request) {
		if c, e := r.Cookie(n.cookie); e == nil {
			n.mu.Lock()
			delete(n.sessions, c.Value)
			n.mu.Unlock()
		}
		respond(w, 200, map[string]bool{"ok": true})
	})
	mux.HandleFunc("POST /api/action", n.action)
	mux.HandleFunc("GET /api/info", func(w http.ResponseWriter, r *http.Request) {
		respond(w, 200, map[string]any{"institution": n.id, "role": n.role(r), "public_key": hex.EncodeToString(n.pin), "chain": os.Getenv("ANCHOR_ADDRESS") != ""})
	})
	mux.HandleFunc("GET /api/checkpoint", n.checkpoint)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, "ok") })
	mux.Handle("/metrics", promhttp.Handler())
	mux.Handle("/", http.FileServer(http.Dir(env("STUDIO_DIR", "studio/public"))))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
		if r.Method == "POST" {
			if !strings.HasPrefix(r.Header.Get("Content-Type"), "application/json") {
				fail(w, 415, "json_required")
				return
			}
			r.Body = http.MaxBytesReader(w, r.Body, 16384)
		}
		mux.ServeHTTP(w, r)
	})
}
func run(cmd *cobra.Command, args []string) error {
	id := env("INSTITUTION", "treasury")
	if id != "treasury" && id != "clinic" {
		return errors.New("unknown institution")
	}
	state := env("SENTINEL_STATE", ".state")
	read := func(name string) ([]byte, error) {
		b, e := os.ReadFile(filepath.Join(state, name))
		if e != nil {
			return nil, e
		}
		return hex.DecodeString(strings.TrimSpace(string(b)))
	}
	pin, e := read("gateway.pub")
	if e != nil || len(pin) != ed25519.PublicKeySize {
		return errors.New("invalid checkpoint key")
	}
	n := node{id: id, state: state, pin: pin, keys: map[string]ed25519.PrivateKey{}, sessions: map[string]session{}, cookie: "sentinel_" + id, gateway: env("GATEWAY_URL", "http://127.0.0.1:8081")}
	transport := http.DefaultTransport.(*http.Transport).Clone()
	if path := os.Getenv("GATEWAY_CA"); path != "" {
		pem, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pem) {
			return errors.New("invalid gateway CA")
		}
		transport.TLSClientConfig = &tls.Config{RootCAs: pool, MinVersion: tls.VersionTLS12}
	}
	n.client = &http.Client{Timeout: 5 * time.Second, Transport: transport}
	actors := []string{id}
	if id == "treasury" {
		actors = append(actors, "pair-17", "auditor")
	}
	for _, a := range actors {
		k, e := read(a + ".key")
		if e != nil || len(k) != 32 {
			return fmt.Errorf("invalid key for %s", a)
		}
		n.keys[a] = ed25519.NewKeyFromSeed(k)
	}
	db, e := sql.Open("sqlite3", filepath.Join(state, id+"-witness.db")+"?_journal_mode=WAL&_busy_timeout=5000")
	if e != nil {
		return e
	}
	defer db.Close()
	n.db = db
	_, e = db.Exec("CREATE TABLE IF NOT EXISTS checkpoints(epoch INTEGER PRIMARY KEY,root TEXT NOT NULL,previous TEXT NOT NULL,size INTEGER NOT NULL); CREATE TABLE IF NOT EXISTS anchors(epoch INTEGER PRIMARY KEY,root TEXT NOT NULL,block INTEGER NOT NULL);CREATE TABLE IF NOT EXISTS chain_cursor(id INTEGER PRIMARY KEY,height INTEGER NOT NULL,hash TEXT NOT NULL)")
	if e != nil {
		return e
	}
	prometheus.MustRegister(processed, requests)
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	if os.Getenv("TRACE_STDOUT") == "1" {
		out, e := stdouttrace.New()
		if e != nil {
			return e
		}
		provider := sdktrace.NewTracerProvider(sdktrace.WithBatcher(out))
		otel.SetTracerProvider(provider)
		defer provider.Shutdown(context.Background())
	}
	go n.syncLoop(ctx)
	if os.Getenv("ANCHOR_ADDRESS") != "" {
		go n.indexLoop(ctx)
	}
	server := http.Server{Addr: env("NODE_LISTEN", "127.0.0.1:8080"), Handler: n.routes(), ReadHeaderTimeout: 4 * time.Second, ReadTimeout: 8 * time.Second, WriteTimeout: 10 * time.Second, IdleTimeout: 60 * time.Second}
	go func() {
		<-ctx.Done()
		shutdown, stop := context.WithTimeout(context.Background(), 3*time.Second)
		defer stop()
		_ = server.Shutdown(shutdown)
	}()
	log.Printf("%s studio listening on %s", id, server.Addr)
	e = server.ListenAndServe()
	if errors.Is(e, http.ErrServerClosed) {
		return nil
	}
	return e
}
func main() {
	root := &cobra.Command{Use: "sentinel-node", Short: "Operate a synthetic SENTINEL institution", RunE: run}
	root.AddCommand(&cobra.Command{Use: "status", Short: "Read this node's durable witness and chain heights", RunE: func(cmd *cobra.Command, args []string) error {
		id := env("INSTITUTION", "treasury")
		if id != "treasury" && id != "clinic" {
			return errors.New("unknown institution")
		}
		path := filepath.Join(env("SENTINEL_STATE", ".state"), id+"-witness.db")
		db, e := sql.Open("sqlite3", "file:"+path+"?mode=ro")
		if e != nil {
			return e
		}
		defer db.Close()
		var epoch, anchor int64
		if e = db.QueryRow("SELECT (SELECT COALESCE(MAX(epoch),0) FROM checkpoints),(SELECT COALESCE(MAX(epoch),0) FROM anchors)").Scan(&epoch, &anchor); e != nil {
			return e
		}
		return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"institution": id, "witness_epoch": epoch, "indexed_anchor_epoch": anchor})
	}})
	if e := root.Execute(); e != nil {
		os.Exit(1)
	}
}
