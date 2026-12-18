/**
 * SimpleTuner Cloudflare Relay Worker + SQLite Durable Objects.
 *
 * Replaces reverse tunnels for remote GPU workers and orchestrators:
 * - WorkerPoolDO: hibernatable WebSocket hub for outbound orchestrator & GPU worker connections.
 * - JobDO: SQLite-backed per-job state, control directives, milestones, and validation manifests.
 * - The orchestrator signs R2 requests. Clients transfer objects directly to storage.
 */

const RELAY_VERSION = "2";
const ALLOWED_MEDIA_PREFIX =
  /^(?:validations\/[A-Za-z0-9_-]+\/[A-Za-z0-9._/-]+|jobs\/[A-Za-z0-9_-]+\/(?:validations|checkpoints|artifacts)\/[A-Za-z0-9._/-]+)$/;

async function timingSafeEqual(a, b) {
  if (!a || !b || typeof a !== "string" || typeof b !== "string") return false;
  const encoder = new TextEncoder();
  const [hashA, hashB] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(a)),
    crypto.subtle.digest("SHA-256", encoder.encode(b)),
  ]);
  const bytesA = new Uint8Array(hashA);
  const bytesB = new Uint8Array(hashB);
  let diff = 0;
  for (let i = 0; i < bytesA.length; i++) {
    diff |= bytesA[i] ^ bytesB[i];
  }
  return diff === 0;
}

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}

async function isOrchestratorAuthorized(request, env) {
  const token = request.headers.get("X-Orchestrator-Token") || "";
  return timingSafeEqual(token, env.ORCHESTRATOR_TOKEN || "");
}

async function isWorkerAuthorized(request, env) {
  const token = request.headers.get("X-Worker-Token") || "";
  if (await timingSafeEqual(token, env.WORKER_SECRET || "")) return true;
  // Also allow orchestrator-scoped bearer token for administrative inspection.
  return isOrchestratorAuthorized(request, env);
}

function validateMediaKey(key) {
  if (!key || key.includes("..") || key.includes("\\") || !ALLOWED_MEDIA_PREFIX.test(key)) {
    return false;
  }
  return true;
}

export class WorkerPoolDO {
  constructor(ctx, env) {
    this.pending = new Map();
    this.ctx = ctx;
    this.env = env;
    this.sql = ctx.storage.sql;
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS workers (
        worker_id TEXT PRIMARY KEY,
        name TEXT NOT NULL DEFAULT '',
        capabilities_json TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL DEFAULT 'online',
        connected_at INTEGER NOT NULL,
        last_seen_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS pending_commands (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        worker_id TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
    `);
  }

  _socketsByTag(tag) {
    return this.ctx.getWebSockets(tag);
  }

  _broadcastToOrchestrators(event) {
    const encoded = JSON.stringify(event);
    for (const ws of this._socketsByTag("orchestrator")) {
      try {
        ws.send(encoded);
      } catch {
        // Closed socket will be cleaned up on webSocketClose.
      }
    }
  }

  _flushPendingForWorker(workerId, ws) {
    const rows = this.sql
      .exec("SELECT id, payload_json FROM pending_commands WHERE worker_id = ? ORDER BY id ASC", workerId)
      .toArray();
    for (const row of rows) {
      ws.send(row.payload_json);
      this.sql.exec("DELETE FROM pending_commands WHERE id = ?", row.id);
    }
  }

  async fetch(request) {
    const url = new URL(request.url);

    if (url.pathname === "/internal/request") {
      const data = await request.json();
      const socket = this._socketsByTag("orchestrator").find((ws) => ws.readyState === 1);
      if (!socket) return jsonResponse({ detail: "Orchestrator disconnected" }, 503);
      const id = crypto.randomUUID();
      return new Promise((resolve) => {
        const timer = setTimeout(() => {
          this.pending.delete(id);
          resolve(jsonResponse({ detail: "Orchestrator timed out" }, 504));
        }, 20000);
        this.pending.set(id, (reply) => {
          clearTimeout(timer);
          this.pending.delete(id);
          resolve(jsonResponse(reply.body, reply.status));
        });
        socket.send(JSON.stringify({ ...data, type: "worker.request", id }));
      });
    }

    if (url.pathname === "/ws/orchestrator") {
      if (request.headers.get("Upgrade")?.toLowerCase() !== "websocket") {
        return jsonResponse({ error: "Expected WebSocket upgrade" }, 426);
      }
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      this.ctx.acceptWebSocket(server, ["orchestrator"]);
      return new Response(null, { status: 101, webSocket: client });
    }

    const workerWsMatch = url.pathname.match(/^\/ws\/worker\/([A-Za-z0-9_-]+)$/);
    if (workerWsMatch) {
      if (request.headers.get("Upgrade")?.toLowerCase() !== "websocket") {
        return jsonResponse({ error: "Expected WebSocket upgrade" }, 426);
      }
      const workerId = workerWsMatch[1];
      const workerName = url.searchParams.get("name") || workerId;
      const now = Date.now();
      this.sql.exec(
        `INSERT INTO workers (worker_id, name, status, connected_at, last_seen_at)
         VALUES (?, ?, 'online', ?, ?)
         ON CONFLICT(worker_id) DO UPDATE SET
           name = excluded.name,
           status = 'online',
           last_seen_at = excluded.last_seen_at`,
        workerId,
        workerName,
        now,
        now,
      );
      const pair = new WebSocketPair();
      const [client, server] = Object.values(pair);
      for (const prior of this._socketsByTag(`worker:${workerId}`)) prior.close(1000, "Reconnected");
      this.ctx.acceptWebSocket(server, ["worker", `worker:${workerId}`]);
      server.serializeAttachment({
        session: url.searchParams.get("session_id"),
        healthProbe: url.searchParams.get("health_probe") === "1",
      });
      this._flushPendingForWorker(workerId, server);
      this._broadcastToOrchestrators({ type: "worker.connected", worker_id: workerId, name: workerName, timestamp: now });
      return new Response(null, { status: 101, webSocket: client });
    }

    if (url.pathname === "/api/workers" && request.method === "GET") {
      const workers = this.sql
        .exec("SELECT worker_id, name, capabilities_json, status, connected_at, last_seen_at FROM workers ORDER BY worker_id")
        .toArray()
        .map((row) => ({
          worker_id: row.worker_id,
          name: row.name,
          capabilities: JSON.parse(row.capabilities_json || "{}"),
          status: row.status,
          connected: this._socketsByTag(`worker:${row.worker_id}`).some(ws => ws.readyState === 1),
          health_probe: this._socketsByTag(`worker:${row.worker_id}`).some(
            ws => ws.readyState === 1 && ws.deserializeAttachment()?.healthProbe,
          ),
          connected_at: row.connected_at,
          last_seen_at: row.last_seen_at,
        }));
      return jsonResponse({
        workers,
        orchestrators_connected: this._socketsByTag("orchestrator").length,
      });
    }

    if (url.pathname === "/api/workers/dispatch" && request.method === "POST") {
      const body = await request.json();
      const workerId = body.worker_id;
      const event = body.event;
      if (!workerId || !event || typeof event !== "object") {
        return jsonResponse({ error: "worker_id and event are required" }, 400);
      }
      const encoded = JSON.stringify(event);
      const sockets = this._socketsByTag(`worker:${workerId}`);
      if (sockets.length > 0) {
        for (const ws of sockets) {
          ws.send(encoded);
        }
        return jsonResponse({ delivered: true, queued: false });
      }
      this.sql.exec(
        "INSERT INTO pending_commands (worker_id, payload_json, created_at) VALUES (?, ?, ?)",
        workerId,
        encoded,
        Date.now(),
      );
      return jsonResponse({ delivered: false, queued: true }, 202);
    }

    if (url.pathname === "/internal/broadcast" && request.method === "POST") {
      const event = await request.json();
      if (event && typeof event === "object") {
        this._broadcastToOrchestrators(event);
      }
      return jsonResponse({ ok: true });
    }

    return jsonResponse({ error: "Not found" }, 404);
  }

  async webSocketMessage(ws, message) {
    let data;
    try {
      data = JSON.parse(typeof message === "string" ? message : new TextDecoder().decode(message));
    } catch {
      return;
    }
    if (!data || typeof data !== "object") return;
    const tags = this.ctx.getTags(ws);
    if (tags.includes("orchestrator")) {
      if (data.type === "worker.response") {
        this.pending.get(data.id)?.(data);
      } else if (data.type === "health.probe" && /^[a-f0-9]{32}$/.test(data.id)) {
        // Signed reads must never enter pending_commands or outlive this worker session.
        const fail = reason => ws.send(JSON.stringify({ type: "health.error", id: data.id, reason }));
        let object;
        try {
          object = await this.env.ARTIFACTS.head(`health/${data.id}`);
        } catch {
          return fail("binding");
        }
        if (!object) return fail("bucket");
        const target = this._socketsByTag(`worker:${data.worker_id}`).find(socket => {
          const info = socket.deserializeAttachment();
          return socket.readyState === 1 && info?.healthProbe && info.session === data.session_id;
        });
        if (!target) return fail("session");
        target.send(JSON.stringify({ type: "health.probe", id: data.id, url: data.url }));
      } else if (data.type === "dispatch" && data.worker_id && data.event) {
        const encoded = JSON.stringify(data.event);
        const sockets = this._socketsByTag(`worker:${data.worker_id}`);
        if (sockets.length > 0) {
          for (const target of sockets) target.send(encoded);
        } else {
          this.sql.exec(
            "INSERT INTO pending_commands (worker_id, payload_json, created_at) VALUES (?, ?, ?)",
            data.worker_id,
            encoded,
            Date.now(),
          );
        }
      } else if (data.type === "ping") {
        ws.send(JSON.stringify({ type: "pong", timestamp: Date.now() }));
      }
      return;
    }

    const workerTag = tags.find((t) => t.startsWith("worker:"));
    if (!workerTag) return;
    const workerId = workerTag.slice("worker:".length);
    const now = Date.now();
    if (data.type === "heartbeat") {
      this.sql.exec(
        "UPDATE workers SET last_seen_at = ?, capabilities_json = COALESCE(?, capabilities_json) WHERE worker_id = ?",
        now,
        data.capabilities ? JSON.stringify(data.capabilities) : null,
        workerId,
      );
      ws.send(JSON.stringify({ type: "heartbeat.ack", timestamp: now }));
      this._broadcastToOrchestrators({ type: "worker.heartbeat", worker_id: workerId, payload: data, timestamp: now });
    } else {
      this.sql.exec("UPDATE workers SET last_seen_at = ? WHERE worker_id = ?", now, workerId);
      this._broadcastToOrchestrators({ type: "worker.event", worker_id: workerId, payload: data, timestamp: now });
    }
  }

  async webSocketClose(ws) {
    if (ws.readyState === 2) ws.close(1000, "Disconnected");
    const tags = this.ctx.getTags(ws);
    const workerTag = tags.find((t) => t.startsWith("worker:"));
    if (!workerTag) return;
    const workerId = workerTag.slice("worker:".length);
    if (!this._socketsByTag(workerTag).some((other) => other !== ws && other.readyState === 1)) {
      const now = Date.now();
      this.sql.exec("UPDATE workers SET status = 'offline', last_seen_at = ? WHERE worker_id = ?", now, workerId);
      this._broadcastToOrchestrators({ type: "worker.disconnected", worker_id: workerId, timestamp: now });
    }
  }
}

export class JobDO {
  constructor(ctx, env) {
    this.ctx = ctx;
    this.env = env;
    this.sql = ctx.storage.sql;
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS job_state (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS directives (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at INTEGER NOT NULL,
        delivered_at INTEGER
      );
      CREATE TABLE IF NOT EXISTS milestones (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        payload_json TEXT NOT NULL DEFAULT '{}',
        created_at INTEGER NOT NULL
      );
      CREATE TABLE IF NOT EXISTS validations (
        delivery_id TEXT PRIMARY KEY,
        step INTEGER,
        timestamp TEXT NOT NULL,
        message TEXT NOT NULL DEFAULT '',
        media_json TEXT NOT NULL,
        created_at INTEGER NOT NULL
      );
    `);
  }

  _setState(key, value) {
    this.sql.exec(
      `INSERT INTO job_state (key, value_json, updated_at) VALUES (?, ?, ?)
       ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at`,
      key,
      JSON.stringify(value),
      Date.now(),
    );
  }

  _pendingDirectives() {
    const rows = this.sql
      .exec("SELECT id, action, payload_json, created_at FROM directives WHERE delivered_at IS NULL ORDER BY id ASC")
      .toArray();
    return rows.map((row) => ({
      id: row.id,
      action: row.action,
      payload: JSON.parse(row.payload_json || "{}"),
      created_at: row.created_at,
    }));
  }

  async _notifyOrchestrators(event) {
    if (!this.env.WORKER_POOL) return;
    try {
      const stub = this.env.WORKER_POOL.get(this.env.WORKER_POOL.idFromName("default"));
      await stub.fetch("https://relay.internal/internal/broadcast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(event),
      });
    } catch {
      // Best-effort live notification; state is already persisted in DO SQLite.
    }
  }

  _extractJobId(url) {
    const match = url.pathname.match(/^\/api\/jobs\/([A-Za-z0-9_-]+)/);
    return match ? match[1] : "";
  }

  async fetch(request) {
    const url = new URL(request.url);
    const jobId = this._extractJobId(url);
    const suffix = url.pathname.replace(/^\/api\/jobs\/[A-Za-z0-9_-]+/, "") || "/";

    if (suffix === "/status" && request.method === "POST") {
      const report = await request.json();
      this._setState("latest_status", report);
      return jsonResponse({ ok: true });
    }

    if (suffix === "/directives" && request.method === "POST") {
      const { acknowledged = [] } = await request.json();
      for (const id of acknowledged) {
        this.sql.exec("UPDATE directives SET delivered_at = ? WHERE id = ?", Date.now(), id);
      }
      return jsonResponse({ directives: this._pendingDirectives() });
    }

    if (suffix === "/directive" && request.method === "POST") {
      const body = await request.json();
      const action = body.action || body.kind;
      if (!["cancel", "checkpoint", "validate", "validation", "runtime_config", "continue"].includes(action)) {
        return jsonResponse({ error: "Unsupported directive action" }, 400);
      }
      this.sql.exec(
        "INSERT INTO directives (action, payload_json, created_at) VALUES (?, ?, ?)",
        action,
        JSON.stringify(body.payload || {}),
        Date.now(),
      );
      return jsonResponse({ ok: true, queued: action }, 202);
    }

    if (suffix === "/milestone" && request.method === "POST") {
      const body = await request.json();
      this.sql.exec(
        "INSERT INTO milestones (event, timestamp, payload_json, created_at) VALUES (?, ?, ?, ?)",
        String(body.event || "unknown"),
        String(body.timestamp || new Date().toISOString()),
        JSON.stringify(body),
        Date.now(),
      );
      await this._notifyOrchestrators({ type: "job.milestone", job_id: jobId, payload: body, timestamp: Date.now() });
      return jsonResponse({ ok: true });
    }

    if (suffix === "/validation" && request.method === "POST") {
      const body = await request.json();
      const deliveryId = String(body.delivery_id || "");
      if (!deliveryId) {
        return jsonResponse({ error: "delivery_id is required" }, 400);
      }
      const images = Array.isArray(body.images) ? body.images : [];
      const videos = Array.isArray(body.videos) ? body.videos : [];
      const audios = Array.isArray(body.audios) ? body.audios : [];
      const flatMedia = [
        ...images.map((item) => ({ ...item, kind: "image" })),
        ...videos.map((item) => ({ ...item, kind: "video" })),
        ...audios.map((item) => ({ ...item, kind: "audio" })),
      ];
      if (!flatMedia.length || flatMedia.some((entry) => {
        if (entry.src && /^https?:\/\//.test(entry.src)) return false;
        return !entry.key?.startsWith(`validations/${jobId}/`) || !validateMediaKey(entry.key) || entry.data || entry.base64;
      })) {
        return jsonResponse({ error: "Expected job-scoped R2 media" }, 400);
      }
      const storedManifest = { media_storage: "cloudflare_r2", images, videos, audios, media: flatMedia };
      const inserted = this.sql.exec(
        `INSERT OR IGNORE INTO validations (delivery_id, step, timestamp, message, media_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?)`,
        deliveryId,
        typeof body.step === "number" ? body.step : null,
        String(body.timestamp || new Date().toISOString()),
        String(body.message || ""),
        JSON.stringify(storedManifest),
        Date.now(),
      );
      if (!inserted.rowsWritten) return jsonResponse({ ok: true, delivery_id: deliveryId });
      await this._notifyOrchestrators({
        type: "job.validation",
        job_id: jobId,
        delivery_id: deliveryId,
        step: typeof body.step === "number" ? body.step : null,
        payload: { ...storedManifest, message: body.message, timestamp: body.timestamp },
        timestamp: Date.now(),
      });
      return jsonResponse({ ok: true, delivery_id: deliveryId });
    }

    if (suffix === "/validations" && request.method === "GET") {
      const rows = this.sql
        .exec("SELECT delivery_id, step, timestamp, message, media_json, created_at FROM validations ORDER BY created_at DESC")
        .toArray()
        .map((row) => {
          const parsed = JSON.parse(row.media_json || "{}");
          const isLegacyList = Array.isArray(parsed);
          return {
            delivery_id: row.delivery_id,
            step: row.step,
            timestamp: row.timestamp,
            message: row.message,
            media_storage: isLegacyList ? "cloudflare_r2" : parsed.media_storage || "inline",
            images: isLegacyList ? [] : parsed.images || [],
            videos: isLegacyList ? [] : parsed.videos || [],
            audios: isLegacyList ? [] : parsed.audios || [],
            media: isLegacyList ? parsed : parsed.media || [],
            created_at: row.created_at,
          };
        });
      return jsonResponse({ validations: rows });
    }

    if ((suffix === "/" || suffix === "/state") && request.method === "GET") {
      const state = {};
      for (const row of this.sql.exec("SELECT key, value_json, updated_at FROM job_state").toArray()) {
        state[row.key] = { value: JSON.parse(row.value_json), updated_at: row.updated_at };
      }
      const milestones = this.sql
        .exec("SELECT event, timestamp, payload_json FROM milestones ORDER BY id ASC")
        .toArray()
        .map((row) => ({ event: row.event, timestamp: row.timestamp, payload: JSON.parse(row.payload_json) }));
      const validations = this.sql
        .exec("SELECT delivery_id, step, timestamp, message, media_json, created_at FROM validations ORDER BY created_at DESC")
        .toArray()
        .map((row) => {
          const parsed = JSON.parse(row.media_json || "{}");
          const isLegacyList = Array.isArray(parsed);
          return {
            delivery_id: row.delivery_id,
            step: row.step,
            timestamp: row.timestamp,
            message: row.message,
            media_storage: isLegacyList ? "cloudflare_r2" : parsed.media_storage || "inline",
            images: isLegacyList ? [] : parsed.images || [],
            videos: isLegacyList ? [] : parsed.videos || [],
            audios: isLegacyList ? [] : parsed.audios || [],
            media: isLegacyList ? parsed : parsed.media || [],
            created_at: row.created_at,
          };
        });
      return jsonResponse({ state, milestones, validations });
    }

    return jsonResponse({ error: "Not found" }, 404);
  }
}

function callOrchestrator(env, data) {
  const pool = env.WORKER_POOL.get(env.WORKER_POOL.idFromName("default"));
  return pool.fetch("https://relay.internal/internal/request", {
    method: "POST", body: JSON.stringify(data),
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/health" && request.method === "GET") {
      return jsonResponse({
        ok: true,
        service: "simpletuner-cloudflare-relay",
        version: RELAY_VERSION,
        r2_bound: Boolean(env.ARTIFACTS),
        health_probe: true,
      });
    }

    // WorkerPoolDO routes
    if (url.pathname === "/ws/orchestrator" || url.pathname === "/api/workers" || url.pathname === "/api/workers/dispatch") {
      if (!(await isOrchestratorAuthorized(request, env))) return jsonResponse({ error: "Unauthorized" }, 401);
      const stub = env.WORKER_POOL.get(env.WORKER_POOL.idFromName("default"));
      return stub.fetch(request);
    }

    if (url.pathname.startsWith("/api/workers/")) {
      if (!(await timingSafeEqual(request.headers.get("X-Relay-Token"), env.WORKER_SECRET))) {
        return jsonResponse({ detail: "Unauthorized" }, 401);
      }
      return callOrchestrator(env, {
        path: url.pathname.slice("/api/workers/".length),
        worker_id: url.searchParams.get("worker_id"),
        worker_token: request.headers.get("X-Worker-Token"),
        session_id: request.headers.get("X-Worker-Session"),
        claim: request.headers.get("X-Worker-Claim"),
        body: request.body ? await request.json() : {},
      });
    }

    if (/^\/ws\/worker\/[A-Za-z0-9_-]+$/.test(url.pathname)) {
      if (!(await isWorkerAuthorized(request, env))) return jsonResponse({ error: "Unauthorized" }, 401);
      const access = await callOrchestrator(env, {
        path: "socket", worker_id: url.pathname.split("/").pop(),
        worker_token: request.headers.get("X-SimpleTuner-Worker-Token"),
        session_id: url.searchParams.get("session_id"),
      });
      if (!access.ok) return access;
      const stub = env.WORKER_POOL.get(env.WORKER_POOL.idFromName("default"));
      return stub.fetch(request);
    }

    // JobDO routes
    const jobMatch = url.pathname.match(/^\/api\/jobs\/([A-Za-z0-9_-]+)(\/.*)?$/);
    if (jobMatch) {
      const jobId = jobMatch[1];
      const suffix = jobMatch[2] || "/";
      const orchestratorOnly = suffix === "/directive" || request.method === "GET";
      const authorized = orchestratorOnly
        ? await isOrchestratorAuthorized(request, env)
        : await isWorkerAuthorized(request, env);
      if (!authorized) return jsonResponse({ error: "Unauthorized" }, 401);
      if (!orchestratorOnly) {
        if (!["/status", "/milestone", "/validation", "/directives"].includes(suffix)) {
          return jsonResponse({ error: "Unknown job operation" }, 404);
        }
        const report = suffix === "/status" || suffix === "/milestone";
        const reply = await callOrchestrator(env, {
          path: "job/" + jobId + (report ? suffix : "/authorize"),
          worker_token: request.headers.get("X-SimpleTuner-Worker-Token"),
          session_id: request.headers.get("X-Worker-Session"),
          body: report ? await request.clone().json() : {},
        });
        if (!reply.ok) return reply;
        const result = await reply.json();
        if (result.terminal) return jsonResponse(result);
      }
      const stub = env.JOB_STATE.get(env.JOB_STATE.idFromName(jobId));
      return stub.fetch(request);
    }

    return jsonResponse({ error: "Not found" }, 404);
  },
};
