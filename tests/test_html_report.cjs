const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function element(tag) {
    const children = [];
    return {
        tag, children, style: {}, classList: { add() {}, remove() {} }, textContent: "",
        set innerHTML(_) { assert.fail("Report text reached an HTML sink"); },
        append(...nodes) { children.push(...nodes); },
        appendChild(node) { children.push(node); },
        replaceChildren(...nodes) { children.splice(0, children.length, ...nodes); },
        insertCell() {
            const cell = element("td");
            children.push(cell);
            return cell;
        }
    };
}

function canvas() {
    const node = element("canvas");
    const drawing = { points: [], messages: [], lines: [] };
    const context = {
        setTransform() { drawing.points = []; drawing.messages = []; drawing.lines = []; drawing.axes = null; },
        beginPath() {},
        moveTo(x, y) { this.start = { x, y }; },
        lineTo(x, y) { drawing.lines.push([this.start, { x, y }]); this.start = { x, y }; },
        stroke() {}, fill() {}, setLineDash() {},
        strokeRect(x, y, width, height) { drawing.axes = { x, y, width, height }; },
        fillText(text) { drawing.messages.push(text); },
        arc(x, y, radius) { drawing.points.push({ x, y, radius }); },
        fillRect(x, y, width, height) {
            drawing.points.push({ x: x + width / 2, y: y + height / 2, radius: width / 2 });
        }
    };
    node.getBoundingClientRect = () => ({ left: 0, top: 0, width: 640, height: 320 });
    node.getContext = () => context;
    return Object.assign(node, { drawing });
}

const nodes = new Map();
function getNode(id) {
    if (!nodes.has(id)) nodes.set(id, id.startsWith("c") ? canvas() : element(id));
    return nodes.get(id);
}

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const document = {
    getElementById: getNode, querySelector: getNode, querySelectorAll: () => [],
    createElement: element, createTextNode: textContent => ({ textContent })
};
vm.runInNewContext(script, { document, window: { devicePixelRatio: 1 } });

const name = 'Fixture <mark data-audit="text">& raw</mark> </script><!--<script>';
assert.equal(getNode("devCards").children[0].children[0].textContent, "[cpu:0] " + name);
assert.equal(getNode("#benchTable tbody").children[0].children[2].textContent, name);
assert.equal(getNode("#diffTable tbody").children[0].children[2].textContent, name);

function insidePlot(drawing, point) {
    const { x, y, width, height } = drawing.axes;
    assert.ok(point.x - point.radius > x && point.x + point.radius < x + width, "X fits inside the plot");
    assert.ok(point.y - point.radius > y && point.y + point.radius < y + height, "Y fits inside the plot");
}

const roofline = getNode("cRoofline");
assert.equal(roofline.drawing.points.length, 2);
for (const point of roofline.drawing.points) insidePlot(roofline.drawing, point);
const high = roofline.drawing.points[0];
roofline.onmousemove({ clientX: high.x, clientY: high.y });
assert.equal(getNode("tip").children[0].textContent, "[cpu:0] " + name);
assert.match(getNode("tip").children[1].textContent, /32768\.0 FLOP\/B\nPerf: 650\.000 TFLOP\/s\nMed: 21\.00 us/);
assert.match(getNode("rooflineStatus").children[2].textContent, /FP16 900\.00 TFLOP\/s/);

const cache = getNode("cCache");
assert.equal(cache.drawing.points.length, 1);
insidePlot(cache.drawing, cache.drawing.points[0]);
assert.ok(cache.drawing.messages.some(label => label.includes("GiB")));

getNode("devPills").children[2].onclick();
assert.match(getNode("rooflineStatus").children[0].textContent, /FP32 unavailable/);
assert.equal(roofline.drawing.points.length, 0);
assert.ok(roofline.drawing.messages.some(label => label.includes("Roofline unavailable")));
assert.ok(cache.drawing.messages.some(label => label.includes("Cache bandwidth unavailable")));

getNode("devPills").children[3].onclick();
assert.match(getNode("rooflineStatus").children[0].textContent, /FP16 900\.00 TFLOP\/s/);
assert.equal(roofline.drawing.points.length, 0);
assert.ok(roofline.drawing.messages.includes("AI (ops/B), reference range"));
const { x, y, width, height } = roofline.drawing.axes;
assert.ok(roofline.drawing.lines.some(([from, to]) =>
    from.x === x && to.x === x + width && from.y === to.y && from.y > y && from.y < y + height),
    "The compute-only plot draws its ceiling across the reference domain");
