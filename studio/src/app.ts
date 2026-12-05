import { verify, Proof, Witness } from "./proof";
type Role = "wallet" | "operator" | "auditor";
interface Info {
  institution: string;
  role: Role | "";
  public_key: string;
  chain: boolean;
}
interface Receipt {
  open_review: boolean;
  id: string;
  at: number;
  institution: string;
  details: {
    decision: string;
    reason?: string;
    observations?: string[];
    kind: string;
    epoch: number;
    risk?: number;
    request_digest?: string;
  };
  batch: number | null;
  appealed: boolean;
}
interface State {
  mandate?: { epoch: number; active: boolean; spent: number; uses: number };
  receipts: Receipt[];
  threshold: number;
}
const el = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;
const esc = (v: unknown) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ]!,
  );
const friendly = (s: string) => s.replaceAll("_", " ");
const title = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const money = (minor: number) =>
  new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR" }).format(
    minor / 100,
  );
const roles = {
  operator: "Institution desk",
  wallet: "Citizen wallet",
  auditor: "Audit desk",
};
let info: Info,
  state: State,
  capability = "",
  selected = "",
  evidence: Proof | undefined,
  witness: Witness | undefined;
async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
  const v = await response.json();
  if (!response.ok) throw Error(friendly(v.error || "Request failed"));
  return v;
}
function command<T>(kind: string, data: unknown = {}) {
  return api<T>("/api/action", { kind, data });
}
function showError(e: unknown) {
  el("message").textContent = e instanceof Error ? e.message : String(e);
}
function click(id: string, fn: () => Promise<void>) {
  const button = el<HTMLButtonElement>(id);
  button.onclick = async () => {
    button.disabled = true;
    el("message").textContent = "";
    try {
      await fn();
    } catch (e) {
      showError(e);
    } finally {
      button.disabled = false;
    }
  };
}
const badge = (s: string) =>
  '<span class="badge ' + esc(s.toLowerCase()) + '">' + esc(s) + "</span>";
function login() {
  const options =
    info.institution === "treasury"
      ? ["operator", "wallet", "auditor"]
      : ["operator"];
  el("screen").innerHTML =
    '<section class="login"><div class="kicker">Institutional studio</div><h1>Access your workspace</h1><p>Sign in to the ' +
    esc(title(info.institution)) +
    ' node to manage synthetic benefit requests and their evidence.</p><form id="login"><label>Workspace<select id="role">' +
    options
      .map((r) => '<option value="' + r + '">' + roles[r as Role] + "</option>")
      .join("") +
    '</select></label><label>Workspace password<input id="password" type="password" required autocomplete="current-password"></label><button>Sign in</button></form></section>';
  el<HTMLFormElement>("login").onsubmit = async (event) => {
    event.preventDefault();
    try {
      await api("/api/login", {
        role: el<HTMLSelectElement>("role").value,
        password: el<HTMLInputElement>("password").value,
      });
      await start();
    } catch (e) {
      showError(e);
    }
  };
}
function operator() {
  return '<h2>Request a benefit payment</h2><label>Authenticated session<select id="profile"><option value="routine">Routine session</option><option value="step-up">Elevated activity</option><option value="stale">Stale telemetry</option></select></label><label>Amount in rupees<input id="amount" type="number" min="0.01" step="0.01" value="12.50"></label><div class="cap">Student support · INR · Synthetic payment</div><div class="actions"><button id="authorize">Authorize request</button></div><div id="outcome" aria-live="polite"></div>';
}
function wallet() {
  return '<h2>Student support mandate</h2><div id="terms"></div><div class="actions"><button id="change"></button></div>';
}
function auditor() {
  return (
    '<h2>Verify a receipt</h2><p class="note">Select a receipt to check its signature, Merkle inclusion and institutional checkpoint.</p><dl class="facts"><dt>Signing algorithm</dt><dd>Ed25519</dd><dt>Commitment</dt><dd>SHA-256</dd><dt>Ledger</dt><dd>' +
    (info.chain ? "Local Anvil" : "Witness log") +
    "</dd></dl>"
  );
}
async function refresh() {
  state = await command<State>("status");
  if (info.role === "wallet" && state.mandate) {
    const m = state.mandate;
    el("terms").innerHTML =
      badge(m.active ? "ACTIVE" : "REVOKED") +
      '<p class="metric">' +
      money(m.spent) +
      '</p><span class="cap">Consumed under this mandate</span><dl class="facts"><dt>Recipient</dt><dd>Treasury</dd><dt>Per payment / total</dt><dd>₹25 / ₹100</dd><dt>Uses</dt><dd>' +
      m.uses +
      " of 8</dd><dt>Minimum interval</dt><dd>2 seconds</dd><dt>State epoch</dt><dd>" +
      m.epoch +
      "</dd></dl>";
    el("change").textContent = m.active
      ? "Revoke mandate"
      : "Grant new mandate";
  }
  el("history").innerHTML = state.receipts.length
    ? state.receipts
        .map(
          (r) =>
            '<button class="receipt" data-id="' +
            esc(r.id) +
            '"><span>' +
            esc(title(friendly(r.details.reason || r.details.kind))) +
            "<small>" +
            esc(r.id.slice(0, 10)) +
            " · " +
            new Date(r.at * 1000).toLocaleTimeString() +
            (r.appealed ? " · appeal received" : "") +
            "</small></span>" +
            badge(r.details.decision) +
            "</button>",
        )
        .join("")
    : '<p class="empty">No receipts yet. Signed decisions will appear here.</p>';
  el("history")
    .querySelectorAll<HTMLButtonElement>("button")
    .forEach(
      (b) => (b.onclick = () => inspect(b.dataset.id!).catch(showError)),
    );
}
async function inspect(id: string) {
  selected = id;
  evidence = undefined;
  witness = undefined;
  const r = state.receipts.find((v) => v.id === id);
  if (!r) return;
  const d = el("detail");
  d.hidden = false;
  d.innerHTML =
    '<h2>Receipt evidence</h2><p class="code">' +
    esc(id) +
    "</p><p>" +
    badge(r.details.decision) +
    " · Epoch " +
    esc(r.details.epoch) +
    '</p><p class="note">' +
    esc(friendly(r.details.reason || r.details.kind)) +
    '</p><p id="verdict" class="result">Checking checkpoint…</p><div class="actions" id="auditActions"></div>';
  const appeal =
    info.role === "wallet" &&
    ["HOLD", "REVIEW", "DENY"].includes(r.details.decision) &&
    !r.appealed;
  if (appeal) {
    el("auditActions").innerHTML =
      '<button class="quiet" id="appeal">Request human review</button>';
    click("appeal", async () => {
      await command("appeal", { id });
      await refresh();
      await inspect(id);
      el("message").textContent = "Review request received. Case " + id;
    });
  }
  if (info.role === "operator" && r.open_review) {
    el("auditActions").innerHTML =
      '<button class="quiet" id="recheck">Recheck with routine session</button>';
    click("recheck", async () => {
      const result = await command<{
        decision: string;
        reason: string;
        capability?: string;
      }>("reassess", { id, session: info.institution + "-routine" });
      displayOutcome(result);
      await refresh();
      el("message").textContent = "Fresh decision: " + result.decision;
    });
  }
  if (info.role !== "wallet" && r.details.observations?.length) {
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = "Observed inputs: " + r.details.observations.join(", ");
    d.append(note);
  }
  const p = await command<Proof & { pending?: boolean }>("proof", { id });
  if (selected !== id) return;
  if (p.pending) {
    el("verdict").textContent =
      "Awaiting batch. Select this receipt again in a moment.";
    return;
  }
  const cp = JSON.parse(p.checkpoint);
  const w = await api<Witness>("/api/checkpoint?epoch=" + cp.epoch);
  if (selected !== id) return;
  if (w.pending) {
    el("verdict").textContent =
      "Awaiting the institutional checkpoint. Select the receipt again shortly.";
    return;
  }
  el("verdict").textContent = await verify(p, info.public_key, w);
  evidence = p;
  witness = w;
  if (info.role === "auditor") {
    el("auditActions").innerHTML =
      '<button class="quiet" id="tamper">Test a modified copy</button><button class="quiet" id="download">Export proof</button>';
    click("tamper", async () => {
      if (!evidence || !witness) return;
      const body = JSON.parse(evidence.body);
      body.details.decision = "ALTERED";
      try {
        await verify(
          { ...evidence, body: JSON.stringify(body) },
          info.public_key,
          witness,
        );
        throw Error("Unexpected verification result");
      } catch (e) {
        if (e instanceof Error && e.message === "Signature mismatch")
          el("verdict").textContent =
            "Modified copy rejected · signature mismatch";
        else throw e;
      }
    });
    click("download", async () => {
      const a = document.createElement("a");
      const u = URL.createObjectURL(
        new Blob([JSON.stringify(evidence, null, 2)], {
          type: "application/json",
        }),
      );
      a.href = u;
      a.download = "receipt-" + id + ".json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(u), 1000);
    });
  }
}
function displayOutcome(r: {
  decision: string;
  reason: string;
  capability?: string;
}) {
  capability = r.capability || "";
  el("outcome").innerHTML =
    '<div class="result">' +
    badge(r.decision) +
    " " +
    esc(friendly(r.reason)) +
    "</div>" +
    (capability
      ? '<div class="actions"><button id="consume">Apply payment</button></div>'
      : "");
  if (capability)
    click("consume", async () => {
      const r = await command<{ decision: string; reason: string }>("consume", {
        capability,
      });
      capability = "";
      el("outcome").innerHTML =
        '<div class="result">' +
        badge(r.decision) +
        " " +
        esc(friendly(r.reason)) +
        "</div>";
      await refresh();
    });
}
async function desk() {
  const role = info.role as Role;
  el("screen").innerHTML =
    '<section class="intro"><div><div class="kicker">' +
    esc(info.institution) +
    " / Local federation</div><h1>" +
    roles[role] +
    '</h1></div><button class="quiet" id="logout">Sign out</button></section><div class="grid"><div><section class="card">' +
    (role === "operator"
      ? operator()
      : role === "wallet"
        ? wallet()
        : auditor()) +
    '</section><section id="detail" class="card detail" hidden></section></div><section class="card"><div class="line"><h2>Decision receipts</h2><button id="refresh" class="quiet">Refresh</button></div><div id="history"></div></section></div>';
  click("logout", async () => {
    await api("/api/logout", {});
    capability = "";
    selected = "";
    await start();
  });
  click("refresh", refresh);
  if (role === "operator") {
    click("authorize", async () => {
      const amount = Math.round(
        Number(el<HTMLInputElement>("amount").value) * 100,
      );
      if (!Number.isSafeInteger(amount) || amount <= 0)
        throw Error("Enter a positive amount in rupees");
      const r = await command<{
        decision: string;
        reason: string;
        capability?: string;
      }>("authorize", {
        session:
          info.institution + "-" + el<HTMLSelectElement>("profile").value,
        holder: "pair-17",
        mandate: "benefit-17",
        resource: "benefit",
        operation: "disburse",
        purpose: "student-support",
        jurisdiction: "demo",
        currency: "INR",
        amount,
        policy: "benefit-v1",
      });
      displayOutcome(r);
      await refresh();
    });
  }
  if (role === "wallet")
    click("change", async () => {
      const m = state.mandate!;
      const data = m.active
        ? { expected: m.epoch }
        : {
            expected: m.epoch,
            terms: {
              holder: "pair-17",
              recipient: "treasury",
              resource: "benefit",
              operation: "disburse",
              purpose: "student-support",
              jurisdiction: "demo",
              currency: "INR",
              per_use: 2500,
              total: 10000,
              uses: 8,
              interval: 2,
              until: Math.floor(Date.now() / 1000) + 86400,
            },
          };
      await command(m.active ? "revoke" : "grant", data);
      await refresh();
    });
  await refresh();
}
async function start() {
  info = await api<Info>("/api/info");
  el("site").textContent = title(info.institution) + " node";
  el("message").textContent = "";
  if (info.role) await desk();
  else login();
}
start().catch(showError);
