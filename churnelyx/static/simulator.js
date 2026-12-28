const $ = (id) => document.getElementById(id);
const inputs = ["offer_cost", "customer_value", "success_rate"];
const whole = (x) => Math.round(x).toLocaleString("en-US");
const percent = (x) => `${Math.round(x * 100)}%`;
const svg = $("curve");
const box = { left: 70, right: 880, top: 24, bottom: 262 };
let points = [];
let latest = 0;

function add(name, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  svg.append(node);
  return node;
}

function draw(result) {
  svg.replaceChildren();
  const values = result.curve.map((p) => p.profit);
  const low = Math.min(0, ...values);
  const high = Math.max(1, ...values, result.profit.model);
  const x = (n) => box.left + (n / result.customers) * (box.right - box.left);
  const y = (v) => box.bottom - ((v - low) / (high - low)) * (box.bottom - box.top);

  add("line", { x1: box.left, x2: box.right, y1: y(0), y2: y(0), stroke: "#9aa7b8" });
  add("text", { x: box.left - 8, y: y(0) + 4, "text-anchor": "end" }, "0");
  add("text", { x: box.left - 8, y: y(high) + 4, "text-anchor": "end" }, whole(high));
  if (low < 0 && y(low) - y(0) > 16) {
    add("text", { x: box.left - 8, y: y(low) + 4, "text-anchor": "end" }, whole(low));
  }
  for (let i = 0; i <= 4; i++) {
    const n = (result.customers * i) / 4;
    add("text", { x: x(n), y: 284, "text-anchor": i === 4 ? "end" : "middle" }, whole(n));
  }
  points = result.curve.map((p) => ({ ...p, x: x(p.contacted), y: y(p.profit) }));
  add("polyline", {
    points: points.map((p) => `${p.x},${p.y}`).join(" "),
    fill: "none", stroke: "#0d9488", "stroke-width": 2.5,
  });
  const cx = x(result.contacted);
  add("line", { x1: cx, x2: cx, y1: box.top, y2: box.bottom, stroke: "#12263f", "stroke-dasharray": "4 4" });
  const flip = cx > 640;
  add("text", { x: cx + (flip ? -8 : 8), y: 16, "text-anchor": flip ? "end" : "start" },
    `Churnelyx contacts ${whole(result.contacted)}`);
  add("circle", { id: "dot", r: 5, fill: "#0d9488", stroke: "#fff", "stroke-width": 2, visibility: "hidden" });
}

svg.addEventListener("pointermove", (event) => {
  if (!points.length) return;
  const rect = svg.getBoundingClientRect();
  const at = ((event.clientX - rect.left) / rect.width) * 900;
  const near = points.reduce((a, b) => (Math.abs(b.x - at) < Math.abs(a.x - at) ? b : a));
  $("dot").setAttribute("cx", near.x);
  $("dot").setAttribute("cy", near.y);
  $("dot").setAttribute("visibility", "visible");
  $("hover").textContent = `Contact the riskiest ${whole(near.contacted)}: expected profit ${whole(near.profit)}`;
});

async function update() {
  const campaign = Object.fromEntries(inputs.map((id) => [id, Number($(id).value)]));
  $("offer_cost_out").textContent = whole(campaign.offer_cost);
  $("customer_value_out").textContent = whole(campaign.customer_value);
  $("success_rate_out").textContent = percent(campaign.success_rate);

  const mine = ++latest; // ignore answers that arrive after a newer request
  try {
    const response = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(campaign),
    });
    if (!response.ok) throw new Error(response.statusText);
    const result = await response.json();
    if (mine !== latest) return;
    $("profit").textContent = whole(result.profit.model);
    $("p_model").textContent = whole(result.profit.model);
    $("p_complained").textContent = whole(result.profit.complained);
    $("p_everyone").textContent = whole(result.profit.everyone);
    $("summary").textContent = result.contacted === 0
      ? "No customer is risky enough to be worth this offer."
      : `Contact the ${whole(result.contacted)} of ${whole(result.customers)} customers with a risk of ` +
        `${percent(result.cutoff)} or more. That reaches ${result.leavers_reached} of the ` +
        `${result.leavers} who left and should keep about ${whole(result.expected_saved)} of them.`;
    draw(result);
  } catch {
    if (mine === latest) $("summary").textContent = "Couldn't update the result. Is the app still running?";
  }
}

for (const id of inputs) $(id).addEventListener("input", update);
update();
