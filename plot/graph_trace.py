#!/usr/bin/env python3

import json
import os
from graphviz import Digraph

with open("graph/nn.json", "r") as file:
    data = json.load(file)

dot = Digraph(format="png")
dot.attr(rankdir="LR", splines="ortho", nodesep="0.5", ranksep="0.8")
dot.attr("node", fontname="Helvetica", fontsize="11")

for val, info in data.items():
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

        for child in info["children"]:
            dot.edge(child, op_id, color="#566573")

os.makedirs("img", exist_ok=True)
dot.render("img/nn", cleanup=True)
