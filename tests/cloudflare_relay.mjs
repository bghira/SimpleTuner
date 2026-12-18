import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import relay, { JobDO, WorkerPoolDO } from "../simpletuner/cloudflare_relay/src/index.js";

function storage() {
  const db = new DatabaseSync(":memory:");
  return { sql: {
    exec(query, ...values) {
      if (query.trim().startsWith("SELECT")) return { toArray: () => db.prepare(query).all(...values) };
      if (!values.length) return db.exec(query);
      return { rowsWritten: db.prepare(query).run(...values).changes };
    },
  } };
}

function setup() {
  const messages = [];
  const env = { ORCHESTRATOR_TOKEN: "admin", WORKER_SECRET: "shared" };
  const socket = {
    readyState: 1,
    send(data) {
      const msg = JSON.parse(data);
      messages.push(msg);
      if (msg.type !== "worker.request") return;
      pool.webSocketMessage(socket, JSON.stringify({
        type: "worker.response", id: msg.id, status: msg.worker_token === "enrolled" ? 200 : 403,
        body: { worker_id: "worker-1" },
      }));
    },
  };
  const pool = new WorkerPoolDO({
    storage: storage(), getWebSockets: tag => tag === "orchestrator" ? [socket] : [],
    getTags: ws => ws === socket ? ["orchestrator"] : [],
  }, env);
  const job = new JobDO({ storage: storage() }, env);
  const binding = obj => ({ idFromName: id => id, get: () => ({
    fetch: (url, init) => obj.fetch(url instanceof Request ? url : new Request(url, init)),
  }) });
  env.WORKER_POOL = binding(pool);
  env.JOB_STATE = binding(job);
  const send = (path, data, headers = {"X-Worker-Token":"shared","X-SimpleTuner-Worker-Token":"enrolled"}) =>
    relay.fetch(new Request("https://relay.example" + path, {
      headers, method: data ? "POST" : "GET", body: JSON.stringify(data),
    }), env);
  return { messages, send };
}

test("health probes verify the bound bucket and only reach the live matching session", async () => {
  const id = "a".repeat(32);
  const messages = [];
  const admin = { send: data => messages.push(JSON.parse(data)) };
  const worker = {
    readyState: 1,
    deserializeAttachment: () => ({ session: "current", healthProbe: true }),
    send: data => messages.push(JSON.parse(data)),
  };
  const ctx = {
    storage: storage(),
    getWebSockets: tag => tag === "worker:gpu" ? [worker] : [admin],
    getTags: ws => ws === admin ? ["orchestrator"] : ["worker", "worker:gpu"],
  };
  const env = { ARTIFACTS: { head: async key => {
    assert.equal(key, "health/" + id);
    return { size: 32 };
  } } };
  const pool = new WorkerPoolDO(ctx, env);
  const probe = { type: "health.probe", id, worker_id: "gpu", session_id: "current", url: "signed" };
  const send = (socket, data) => pool.webSocketMessage(socket, JSON.stringify(data));
  await send(admin, probe);
  assert.deepEqual(messages.pop(), { type: "health.probe", id, url: "signed" });
  await send(worker, { type: "health.result", id, digest: "digest" });
  const reply = messages.pop();
  assert.equal(reply.type, "worker.event");
  assert.equal(reply.worker_id, "gpu");
  assert.equal(reply.payload.id, id);
  await send(admin, { ...probe, session_id: "expired" });
  assert.deepEqual(messages.pop(), { type: "health.error", id, reason: "session" });
  worker.readyState = 3;
  await send(admin, probe);
  assert.equal(messages.pop().reason, "session");
  assert.deepEqual(ctx.storage.sql.exec("SELECT * FROM pending_commands").toArray(), []);
  worker.readyState = 1;
  env.ARTIFACTS.head = async () => null;
  await send(admin, probe);
  assert.deepEqual(messages.pop(), { type: "health.error", id, reason: "bucket" });
  await send(worker, probe);
  assert.equal(messages.pop().type, "worker.event");
  assert.equal(messages.length, 0);
});

test("worker authentication and registration round-trip through the outbound socket", async () => {
  const { messages, send } = setup();
  const path = "/api/workers/register";
  const headers = {"X-Worker-Token":"enrolled","X-Relay-Token":"shared"};
  assert.equal((await send(path, {}, {})).status, 401);
  assert.equal((await send(path, {}, {...headers, "X-Worker-Token":"wrong"})).status, 403);
  const reply = await send(path, {name:"gpu"}, headers);
  assert.equal((await reply.json()).worker_id, "worker-1");
  assert.equal(messages.at(-1).path, "register");
  assert.equal((await send("/api/jobs/run/status", {}, {"X-Worker-Token":"shared"})).status, 403);
  assert.equal((await send("/api/media/validations/run/image.png", {})).status, 404);
});

test("progress never consumes directives, and repeated validation deliveries notify only once", async () => {
  const { messages, send } = setup();
  const admin = {"X-Orchestrator-Token":"admin"};
  const path = "/api/jobs/run";
  for (const action of ["validate", "runtime_config", "checkpoint", "continue", "cancel"]) {
    assert.equal((await send(path + "/directive", {action}, admin)).status, 202);
  }
  assert.equal((await send(path + "/status", {status:"running"})).status, 200);
  for (let i = 0; i < 2; i++) {
    const { directives } = await (await send(path + "/directives", {})).json();
    assert.equal(directives.length, 5);
  }
  const ack = await send(path + "/directives", {acknowledged:[1,2,3,4,5]});
  assert.deepEqual((await ack.json()).directives, []);
  const manifest = {
    delivery_id:"one", step:2,
    images:[{key:"validations/run/step-2/one/image.png", prompt:"blue car", seed:0}],
  };
  for (const key of ["validations/other/image.png", "validations/run/../../image.png"]) {
    assert.equal((await send(path + "/validation", {...manifest, images:[{key}]})).status, 400);
  }
  for (let i = 0; i < 2; i++) assert.equal((await send(path + "/validation", manifest)).status, 200);
  const state = await (await send(path, undefined, admin)).json();
  assert.equal(state.validations.length, 1);
  assert.equal(state.validations[0].step, manifest.step);
  assert.deepEqual(state.validations[0].images, manifest.images);
  assert.equal(messages.filter(m => m.type === "job.validation").length, 1);
});
