const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");

const source = readFileSync("static/app.js", "utf8");
const token = { type: "token", text: "नमस्ते" };
const done = { type: "done", backend: "embedded", model: "local" };

function stream(...events) {
  const data = events.map(e => "data: " + JSON.stringify(e) + "\n\n").join("");
  const bytes = new TextEncoder().encode(data);
  const chunks = [bytes.slice(0, 34), bytes.slice(34)];
  const reader = { read: async () => chunks.length ? { value: chunks.shift() } : { done: true } };
  return { ok: true, body: { getReader: () => reader } };
}

function dashboard(firstResponse) {
  const requests = [];
  const elements = {};
  const element = () => ({
    value: "", style: {}, classList: { add() {} }, remove() {}, appendChild() {},
    addEventListener(name, fn) { this[name] = fn; },
  });
  const get = id => elements[id] ??= element();
  const document = { getElementById: get, createElement: element, querySelectorAll: () => [] };
  function fetch(url, options) {
    if (url !== "/api/chat/stream") return new Promise(() => {});
    requests.push({ ...JSON.parse(options.body), signal: options.signal });
    return requests.length === 1 ? firstResponse : stream(token, done);
  }
  vm.runInNewContext(source, { document, fetch, AbortController, TextDecoder });
  get("chatTemp").value = "0";
  function send(text) {
    get("chatInput").value = text;
    return get("chatSendBtn").click();
  }
  return { get, requests, send };
}

test("zero temperature and complete multilingual turns survive the next send", async () => {
  const { send, requests } = dashboard(stream(token, done));
  await send("one");
  await send("two");
  assert.equal(requests[0].temperature, 0);
  assert.deepEqual(requests[1].messages.map(m => m.content), ["one", token.text, "two"]);
});

for (const [name, response] of [
  ["HTTP error", { ok: false, json: async () => ({ error: "offline" }) }],
  ["stream error", stream(token, { type: "error", error: "failed" })],
  ["interrupted stream", stream(token)],
]) {
  test(name + " does not pollute the next request", async () => {
    const { send, requests, get } = dashboard(response);
    await send("failed turn");
    assert.equal(get("chatActiveInfo").textContent, "Error");
    await send("retry");
    assert.deepEqual(requests[1].messages, [{ role: "user", content: "retry" }]);
  });
}

test("Clear cancels the old request and ignores a late response", async () => {
  let finish;
  const { send, requests, get } = dashboard(new Promise(resolve => { finish = resolve; }));
  const pending = send("old");
  get("chatClearBtn").click();
  finish(stream(token, done));
  await pending;
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(get("chatActiveInfo").textContent, "Ready");
  await send("new");
  assert.deepEqual(requests[1].messages, [{ role: "user", content: "new" }]);
});

test("Stop before the first token keeps the next turn clean", async () => {
  let cancel;
  const { send, requests, get } = dashboard(new Promise((_, reject) => { cancel = reject; }));
  const pending = send("cancelled");
  get("chatStopBtn").click();
  cancel({ name: "AbortError" });
  await pending;
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(get("chatActiveInfo").textContent, "Stopped");
  await send("next");
  assert.deepEqual(requests[1].messages, [{ role: "user", content: "next" }]);
});
