#!/usr/bin/env python3
from collections import defaultdict, Counter
from functools import lru_cache
import argparse
import json
from pathlib import Path
from graphviz import Digraph


parser = argparse.ArgumentParser(description="Render a Micrograd computational graph or neural network.")
parser.add_argument("graph", help="Graph name in graph/ or path to a JSON file")
parser.add_argument("--nn", action="store_true", help="Collapse tanh neurons into single nodes")
parser.add_argument("--weights", action="store_true", help="Show connection weights in NN mode")
parser.add_argument("-o", "--output", type=Path, help="Output PNG path (default: img/<graph>[_nn][_weights].png)")
args = parser.parse_args()
if args.weights and not args.nn:
  parser.error("--weights requires --nn")

path = Path(args.graph).expanduser()
name = path if path.suffix == ".json" else path.with_suffix(".json")
candidates = [path, name, Path("graph") / name, Path(__file__).resolve().parent / "graph" / name, Path(__file__).resolve().parent / name]
path = next((p.resolve() for p in candidates if p.is_file()), None)
if path is None:
  parser.error(f"JSON file not found. Tried: {', '.join(str(p.resolve()) for p in candidates)}")

with path.open("r") as file:
  data = json.load(file)

suffix = "_nn_weights" if args.weights else "_nn" if args.nn else ""
output = (args.output or Path("img") / f"{path.stem}{suffix}.png").expanduser().resolve()
if output.suffix != ".png":
  parser.error("--output must be a .png filename")
output.parent.mkdir(parents=True, exist_ok=True)


def save_graph(dot):
  try:
    rendered = Path(dot.render(filename=str(output.with_suffix("")), cleanup=True)).resolve()
  except Exception as error:
    parser.exit(1, f"Graphviz rendering failed: {error}\n")
  if not rendered.is_file() or rendered.stat().st_size == 0:
    parser.exit(1, f"Graphviz did not create an image: {rendered}\n")
  print(f"Image created: {rendered}")


def extract_network(data):
  # Matches tanh(b + w0*x0 + ... + wn*xn), with the
  # accumulator first in each + and the weight first in each *.
  neurons = {}
  internal = set()
  parameters = set()
  inputs = set()
  uses = Counter(c for v in data.values() for c in v["children"])

  def is_leaf(node):
    return not data[node]["children"] and data[node]["op"] == "none"

  def claim(node):
    if node in internal or uses[node] != 1:
      raise ValueError(f"{node}: shared internal operation")
    internal.add(node)

  def operands(node, op, count):
    info = data[node]
    if info["op"] != op or len(info["children"]) != count:
      raise ValueError(f"{node}: expected {op} with {count} operands")
    return info["children"]

  for node, info in data.items():
    if info["op"] != "tanh":
      continue

    acc, = operands(node, "tanh", 1)
    connections = []

    while data[acc]["op"] == "+":
      claim(acc)
      acc, product = operands(acc, "+", 2)
      claim(product)
      weight, source = operands(product, "*", 2)

      if not is_leaf(weight):
        raise ValueError(f"{weight}: expected a weight leaf")
      if not (is_leaf(source) or data[source]["op"] == "tanh"):
        raise ValueError(f"{source}: expected an input or a neuron")

      parameters.add(weight)
      if is_leaf(source):
        inputs.add(source)
      connections.append((source, weight))

    if not is_leaf(acc) or not connections:
      raise ValueError(f"{node}: expected bias + weighted inputs")

    parameters.add(acc)
    neurons[node] = {"bias": acc, "connections": connections[::-1]}

  if not neurons:
    raise ValueError("No tanh neurons found")

  if inputs & parameters:
    raise ValueError("A leaf is used both as an input and a parameter")

  if set(data) != internal | parameters | inputs | set(neurons):
    raise ValueError("Graph contains nodes outside the supported neuron pattern")

  return inputs, neurons


def render_network(data, show_weights=False):
  inputs, neurons = extract_network(data)
  columns = defaultdict(list)

  @lru_cache(maxsize=None)
  def get_layer(node):
    if node in inputs:
      return 0
    return 1 + max(get_layer(source) for source, _ in neurons[node]["connections"])

  def node_order(node):
    # Keep id_2 before id_10, while also accepting other names.
    tail = node.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, node)

  for node in sorted(inputs | set(neurons), key=node_order):
    columns[get_layer(node)].append(node)

  outputs = set(neurons) - {
      source for info in neurons.values() for source, _ in info["connections"]
  }

  dot = Digraph(format="png")
  dot.attr(rankdir="LR", splines="spline" if show_weights else "line",
           nodesep="0.35", ranksep="1.25", bgcolor="white")
  dot.attr("node", fontname="Helvetica", fontsize="11",
           shape="circle", style="filled", width="1.05", height="1.05")
  dot.attr("edge", color="#90A4AE", arrowsize="0.5", fontname="Helvetica", fontsize="9")

  for layer, nodes in sorted(columns.items()):
    with dot.subgraph(name=f"layer_{layer}") as s:
      s.attr(rank="same")
      for node in nodes:
        if node in inputs:
          fill, border = "#F2FAFF", "#88C5EE"
        elif node in outputs:
          fill, border = "#FFF3CD", "#D39B35"
        else:
          fill, border = "#ABEBC6", "#28B463"
        label = f"{node}\\n{data[node]['data']}"
        s.node(node, label=label, fillcolor=fill, color=border)

      for first, second in zip(nodes, nodes[1:]):
        s.edge(first, second, style="invis", weight="100")

  # Distinguish outgoing connections from different neurons in each layer.
  palette = ["#2563AB", "#B45309", "#087F5B", "#8B46A8", "#A33E58", "#526578"]
  edge_colors = {node: palette[i % len(palette)]
                 for nodes in columns.values() for i, node in enumerate(nodes)}

  for target, info in neurons.items():
    for source, weight in info["connections"]:
      attrs = {}
      if show_weights:
        color = edge_colors[source]
        attrs = {"label": str(data[weight]["data"]),
                 "color": color, "fontcolor": color, "penwidth": "1.1"}
      dot.edge(source, target, **attrs)

  save_graph(dot)


if args.nn:
  try:
    render_network(data, args.weights)
  except (ValueError, KeyError, RecursionError) as error:
    parser.exit(1, f"Cannot reconstruct NN: {error}\n")
  raise SystemExit(0)


dot = Digraph(format="png")
dot.attr(rankdir="LR", splines="ortho", nodesep="0.5", ranksep="0.8")
dot.attr("node", fontname="Helvetica", fontsize="11")

depths = {}


def get_depth(val):
  if val in depths:
    return depths[val]
  children = data[val]["children"]
  if not children:
    depths[val] = 0
  else:
    depths[val] = max(get_depth(c) for c in children) + 2
  return depths[val]


for val in data:
  get_depth(val)

columns = defaultdict(list)

for val, info in data.items():
  val_depth = depths[val]
  columns[val_depth].append(val)

  label = f"{{ {val} | {{ data: {info['data']} | gradient: {info['gradient']} }} }}"
  dot.node(
      val,
      label=label,
      shape="record",
      style="filled,rounded",
      fillcolor="#F2FAFF",
      color="#88C5EE",
  )

  if info["children"]:
    op_id = f"{val}_{info['op']}"
    columns[val_depth - 1].append(op_id)

    dot.node(
        op_id,
        label=info["op"],
        shape="circle",
        style="filled",
        fillcolor="#ABEBC6",
        color="#28B463",
        width="0.5",
        fixedsize="true",
    )
    dot.edge(op_id, val, color="#566573")

    set_edges = set()
    for child in info["children"]:
      edge = (child, op_id)
      if edge not in set_edges:
        set_edges.add(edge)
        dot.edge(child, op_id, color="#566573")


for step, node_ids in columns.items():
  with dot.subgraph() as s:
    s.attr(rank="same")
    for node_id in node_ids:
      s.node(node_id)

save_graph(dot)
