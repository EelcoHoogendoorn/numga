// The live page's script run headless in Node, its GPU and its document stood in for, so that an error in its own
// JavaScript shows before a reader meets it. The GPU's work is not done: every number it would read back is random,
// which gives the page's logic matrices and level diagrams of their real shapes. The page loads its first scene, and
// then the keys N, P, B and Y, refinement off and on, a move of the separation slider and of the field slider, and M
// are pressed or moved in turn.
//
//     node examples/standard_model/fine_structure/spatial_web_headless.mjs
//
// prints what the page showed after each and every error it caught, and exits with a failure if there was one.

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "electron_webgpu.html"), "utf8");
const script = page.slice(page.indexOf("<script>") + "<script>".length, page.indexOf("</script>"));

// --- the document ---
const elements = new Map();
const listeners = {};
function element(id) {
  if (!elements.has(id)) {
    const context2d = new Proxy({ measureText: text => ({ width: 6 * String(text).length }) }, {
      get: (target, name) => (name in target ? target[name] : () => {}),
      set: () => true,
    });
    elements.set(id, {
      id, textContent: "", hidden: false, value: "0", min: "0", max: "1", width: 0, height: 0, style: {},
      classList: { toggle() {} },
      handlers: {},
      addEventListener(type, handler) { this.handlers[type] = handler; },
      getContext(kind) {
        return kind === "2d" ? context2d : { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) };
      },
      getBoundingClientRect: () => ({ left: 0, width: 640 }),
      setPointerCapture() {},
    });
  }
  return elements.get(id);
}
globalThis.document = { getElementById: element, querySelector: selector => element(selector) };
globalThis.window = { devicePixelRatio: 1, addEventListener: (type, handler) => { listeners[type] = handler; } };
globalThis.location = { search: "" };
let frames = 0;
globalThis.requestAnimationFrame = callback => setTimeout(() => { frames += 1; callback(performance.now()); }, 4);

// --- the GPU, its work left undone and its readbacks random ---
// A readback of a square of complex numbers is a block's pairings: a random Hermitian matrix that is positive, of
// falling weights, as a filtered block's overlaps are, its diagonal turned a little as a state's pairing with itself a
// step on is, by a turn of an energy near the wells' levels. Any other is random numbers between nothing and one.
function pairings(count) {
  const vectors = Array.from({ length: count }, (_, index) => Array.from({ length: count }, () => [Math.random() - 0.5, Math.random() - 0.5].map(part => part * 0.5 ** index)));
  const numbers = new Float32Array(2 * count * count);
  for (let first = 0; first < count; first++) for (let second = 0; second < count; second++) {
    for (const vector of vectors) {
      const [a, b] = vector[first], [c, d] = vector[second];
      numbers[2 * (first * count + second)] += a * c + b * d;
      numbers[2 * (first * count + second) + 1] += a * d - b * c;
    }
  }
  for (let index = 0; index < count; index++) numbers[2 * (index * count + index) + 1] = -(0.35 + 0.1 * Math.random()) * numbers[2 * (index * count + index)];
  return numbers;
}
class GPUBuffer {
  constructor({ size, usage }) { this.size = size; this.usage = usage; }
  async mapAsync() {}
  getMappedRange() {
    const count = Math.round(Math.sqrt(this.size / 8));
    if (count > 1 && 8 * count * count === this.size) return pairings(count).buffer;
    return Float32Array.from({ length: this.size / 4 }, () => Math.random()).buffer;
  }
  unmap() {}
  destroy() {}
}
globalThis.GPUBuffer = GPUBuffer;
globalThis.GPUBufferUsage = { STORAGE: 128, COPY_SRC: 4, COPY_DST: 8, MAP_READ: 1, UNIFORM: 64 };
globalThis.GPUShaderStage = { COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };
globalThis.GPUTextureUsage = { STORAGE_BINDING: 8, TEXTURE_BINDING: 4 };
const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, draw() {}, end() {} };
const device = {
  createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
  createBindGroupLayout: () => ({}),
  createPipelineLayout: () => ({}),
  createComputePipelineAsync: async () => ({}),
  createRenderPipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
  createBuffer: descriptor => new GPUBuffer(descriptor),
  createTexture: () => ({ createView: () => ({}) }),
  createSampler: () => ({}),
  createBindGroup: descriptor => {
    for (const entry of descriptor.entries) {
      const resource = entry.resource;
      if (resource && resource.buffer && !(resource.buffer instanceof GPUBuffer)) throw new Error(`binding ${entry.binding} holds no buffer`);
    }
    return {};
  },
  createCommandEncoder: () => ({ beginComputePass: () => pass, beginRenderPass: () => pass, copyBufferToBuffer() {}, clearBuffer() {}, finish: () => ({}) }),
  queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: async () => {} },
  addEventListener() {},
  lost: new Promise(() => {}),
};
const adapter = { limits: { maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 1 << 30, maxStorageBuffersPerShaderStage: 10 },
                  requestDevice: async () => device };
Object.defineProperty(globalThis, "navigator", {
  value: { gpu: { requestAdapter: async () => adapter, getPreferredCanvasFormat: () => "bgra8unorm" } }, configurable: true });

// --- the run ---
const caught = [];
globalThis.caught = caught;
process.on("unhandledRejection", reason => caught.push(String(reason && reason.stack || reason)));
const wait = milliseconds => new Promise(resolve => setTimeout(resolve, milliseconds));
const text = ids => ids.map(id => element(id).textContent).join(" · ");
const shown = () => ({ state: text(["state_name", "state_spin", "state_residual", "state_refinement"]),
                       pace: text(["pace_scene", "pace_fps", "pace_steps", "pace_count"]),
                       levels: text(["level_0", "level_1", "level_2", "level_3", "levels_state"]),
                       error: element("error_line").textContent, status: element("status").textContent });
function press(key, shiftKey = false) {
  if (!listeners.keydown) {
    console.log("the page did not start:\n" + caught.join("\n"));
    process.exit(1);
  }
  listeners.keydown({ key, metaKey: false, ctrlKey: false, altKey: false, shiftKey, repeat: false, preventDefault() {} });
}
// The page's script runs as the browser runs it, in the global scope; an error that stops it from starting is kept
// whole, with its stack.
(0, eval)(script.replace("start().catch(error => ", "start().catch(error => (caught.push(String(error.stack)), 0) || "));
async function settled(label) {
  await wait(4000);
  const now = shown();
  console.log(`${label}: ${now.state} | ${now.pace} | ${now.levels} | ${now.status}`);
  if (now.error) caught.push(`${label}: ${now.error}`);
  if (now.status.startsWith("The live view needs")) caught.push(`${label}: ${now.status}`);
  element("error_line").textContent = "";
}
await settled("load");
for (const key of ["n", "p", "b", "y"]) {
  press(key);
  await settled(key.toUpperCase());
}
press("r");
await wait(8000);
await settled("R off");
press("r");
// Each slider set far along its range, the setup gliding there.
for (const [name, values] of [["separation", ["0", "9", "1.8"]], ["velocity", ["0.22", "0.48", "0.4"]], ["field", ["0.25", "0"]]]) {
  for (const value of values) {
    const slider = element(name);
    slider.value = value;
    slider.handlers.input();
    await settled(`${name} ${value}`);
  }
}
press("2");
await settled("scene 2");
press("3");
await settled("scene 3");
press("m");
await settled("M");
console.log(`${frames} frames drawn`);
if (caught.length) {
  console.log("errors:\n" + caught.join("\n"));
  process.exit(1);
}
console.log("no errors");
process.exit(0);
