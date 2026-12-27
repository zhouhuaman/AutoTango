/* AutoTango v4 Studio — Zero-Dependency CSP-Safe Read-Only Interactive Controller */
(function () {
  "use strict";

  var API_BASE = "/api/autotango/v4/training";
  var CONTRACT_LAYERS = ["sched", "parallel", "graph", "comm", "kir"];
  var LAYER_LABELS = {
    sched: "调度层 (sched)",
    parallel: "并行层 (parallel)",
    graph: "图编译层 (graph)",
    comm: "通信层 (comm)",
    kir: "算子核层 (kir)"
  };
  var LAYER_COLORS = {
    sched: "#38bdf8",
    parallel: "#818cf8",
    graph: "#c084fc",
    comm: "#fbbf24",
    kir: "#34d399"
  };
  var METRIC_KEYS = [
    "mfu",
    "step_ns",
    "peak_hbm_bytes",
    "bubble_ratio",
    "comm_exposed_ratio"
  ];
  var METRIC_LABELS = {
    mfu: "算力利用率 (mfu)",
    step_ns: "单步耗时 (step_ns)",
    peak_hbm_bytes: "峰值显存 (peak_hbm_bytes)",
    bubble_ratio: "流水气泡率 (bubble_ratio)",
    comm_exposed_ratio: "暴露通信比 (comm_exposed_ratio)"
  };

  var studioState = {
    snapshot: null,
    collapsedLayers: {},
    layerOffsets: {},
    selectedGraphItem: null,
    timelineEvents: [],
    timelineCursor: null,
    overlayEventsByNode: {},
    overlayTrialId: "",
    frontierPoints: [],
    frontierCursor: null,
    creditItems: [],
    creditsCursor: null,
    patchItems: [],
    patchesCursor: null,
    agentItems: [],
    agentsCursor: null,
    compareData: { ms17: null, tt23: null }
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function clearNode(node) {
    if (!node) {
      return;
    }
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i += 1) {
        var k = keys[i];
        var v = attrs[k];
        if (v === null || v === undefined) {
          continue;
        }
        if (k === "className") {
          node.className = String(v);
        } else if (k === "text") {
          node.textContent = String(v);
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children) {
      for (var j = 0; j < children.length; j += 1) {
        var child = children[j];
        if (child === null || child === undefined) {
          continue;
        }
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function svgEl(svgRoot, tag, attrs, textVal) {
    var ns = svgRoot.namespaceURI;
    var node = document.createElementNS(ns, tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i += 1) {
        var k = keys[i];
        var v = attrs[k];
        if (v !== null && v !== undefined) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (textVal !== undefined && textVal !== null) {
      node.textContent = String(textVal);
    }
    return node;
  }

  function fmtNsToMs(ns) {
    if (typeof ns !== "number" || !isFinite(ns)) {
      return "--";
    }
    if (ns >= 1e6) {
      return (ns / 1e6).toFixed(3) + " ms";
    }
    if (ns >= 1e3) {
      return (ns / 1e3).toFixed(2) + " us";
    }
    return String(ns) + " ns";
  }

  function fmtBytesToGiB(bytes) {
    if (typeof bytes !== "number" || !isFinite(bytes)) {
      return "--";
    }
    var gib = bytes / (1024 * 1024 * 1024);
    if (gib >= 0.01) {
      return gib.toFixed(3) + " GiB";
    }
    if (bytes >= 1024 * 1024) {
      return (bytes / (1024 * 1024)).toFixed(2) + " MiB";
    }
    if (bytes >= 1024) {
      return (bytes / 1024).toFixed(2) + " KiB";
    }
    return String(bytes) + " B";
  }

  function fmtRatioPct(r) {
    if (typeof r !== "number" || !isFinite(r)) {
      return "--";
    }
    return (r * 100).toFixed(2) + "%";
  }

  function fmtMetricDisplay(key, val) {
    if (val === null || val === undefined) {
      return "--";
    }
    if (key === "step_ns") {
      return fmtNsToMs(val);
    }
    if (key === "peak_hbm_bytes") {
      return fmtBytesToGiB(val);
    }
    return fmtRatioPct(val);
  }

  function shortHash(h) {
    if (!h) {
      return "--";
    }
    return h.length > 14 ? h.slice(0, 12) + "..." : h;
  }

  function buildQueryString(params) {
    var parts = [];
    var keys = Object.keys(params);
    for (var i = 0; i < keys.length; i += 1) {
      var k = keys[i];
      var v = params[k];
      if (v !== null && v !== undefined && v !== "") {
        parts.push(encodeURIComponent(k) + "=" + encodeURIComponent(String(v)));
      }
    }
    return parts.length ? "?" + parts.join("&") : "";
  }

  function fetchApiJson(subpath, params) {
    var url = API_BASE + subpath + buildQueryString(params || {});
    return fetch(url, {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" }
    }).then(function (resp) {
      return resp.json().then(function (data) {
        if (!resp.ok) {
          var err = new Error(data && data.code ? data.code : "HTTP_" + resp.status);
          err.status = resp.status;
          err.payload = data;
          throw err;
        }
        return data;
      });
    });
  }

  function showAlert(msg, isError) {
    var banner = byId("alert-banner");
    if (!banner) {
      return;
    }
    if (!msg) {
      banner.className = "alert-banner hidden";
      banner.textContent = "";
      return;
    }
    banner.className = isError ? "alert-banner alert-error" : "alert-banner";
    banner.textContent = msg;
  }

  function updateHeaderAndKpis(snapshot) {
    var stateBadge = byId("badge-state");
    var levelBadge = byId("badge-level");
    var verdictBadge = byId("badge-verdict");
    var stateMap = { empty: "空仓待命 (empty)", ready: "就绪 (ready)", stale: "历史回退快照 (stale)" };

    stateBadge.textContent = "状态: " + (stateMap[snapshot.state] || snapshot.state);
    stateBadge.className = "badge " + (
      snapshot.state === "ready" ? "badge-ready" :
      snapshot.state === "stale" ? "badge-stale" : "badge-neutral"
    );

    var res = snapshot.result;
    if (res) {
      var evKind = (res.level === "V2" || res.level === "V3") ? "真机实测" : "虚拟验证";
      levelBadge.textContent = "证据等级: " + res.level + " · " + res.backend + " (" + evKind + ")";
      verdictBadge.textContent = "裁决: " + res.verdict;
      verdictBadge.className = "badge " + (
        res.verdict === "pass" ? "badge-pass" :
        res.verdict === "reject" ? "badge-reject" : "badge-warn"
      );
      var vm = res.vm || {};
      byId("meta-vm").textContent = "HCCL-VM: runner=" + (vm.runner || "skip") +
        " / checker=" + (vm.checker || "skip") + " / self=" + (vm.self_check || "skip");
    } else {
      levelBadge.textContent = "证据等级: 无";
      verdictBadge.textContent = "裁决: 无";
      verdictBadge.className = "badge badge-neutral";
      byId("meta-vm").textContent = "HCCL-VM: 未执行";
    }

    byId("meta-run").textContent = "运行: " + (snapshot.run_id || "未提交");
    byId("meta-trial").textContent = "候选: " + (snapshot.trial_id || "无");
    byId("meta-framework").textContent = "框架: " + (
      snapshot.fsir ? (snapshot.fsir.framework + " @ " + snapshot.fsir.profile) : "--"
    );
    byId("meta-snapshot").textContent = "快照摘要: " + shortHash(snapshot.snapshot_id);

    var metrics = res && res.metrics ? res.metrics : null;
    byId("kpi-mfu").textContent = metrics ? fmtRatioPct(metrics.mfu) : "--";
    byId("kpi-mfu-raw").textContent = metrics ? ("原始比率: " + metrics.mfu.toFixed(6)) : "无实测或预测值";

    byId("kpi-step").textContent = metrics ? fmtNsToMs(metrics.step_ns) : "--";
    byId("kpi-step-raw").textContent = metrics ? ("原始 ns: " + String(metrics.step_ns)) : "无实测或预测值";

    byId("kpi-hbm").textContent = metrics ? fmtBytesToGiB(metrics.peak_hbm_bytes) : "--";
    byId("kpi-hbm-raw").textContent = metrics ? ("原始 B: " + String(metrics.peak_hbm_bytes)) : "无实测或预测值";

    byId("kpi-bubble").textContent = metrics ? fmtRatioPct(metrics.bubble_ratio) : "--";
    byId("kpi-bubble-raw").textContent = metrics ? ("原始比率: " + metrics.bubble_ratio.toFixed(6)) : "无实测或预测值";

    byId("kpi-comm").textContent = metrics ? fmtRatioPct(metrics.comm_exposed_ratio) : "--";
    byId("kpi-comm-raw").textContent = metrics ? ("原始比率: " + metrics.comm_exposed_ratio.toFixed(6)) : "无实测或预测值";

    populateTrialDropdown(snapshot);
  }

  function renderVirtualProfile(p) {
    var section = byId("v15-profile");
    section.classList.toggle("hidden", !p);
    if (!p) { return; }
    var gate = byId("v15-gate");
    gate.className = "badge " + (p.tiny_passed ? "badge-pass" : "badge-warn");
    gate.textContent = "Tiny 数值门禁 · " + (p.tiny_passed === null ? "未执行" :
      p.tiny_passed ? "通过" : "未通过");
    var grid = byId("v15-metrics");
    clearNode(grid);
    var warnings = p.implicit_syncs.concat(p.silent_fallbacks);
    var rows = [
      ["虚拟单步", p.step_time_ms.toFixed(3) + " ms", p.op_count + " 个算子 · " + p.comm_count + " 次通信"],
      ["融合命中率", fmtRatioPct(p.fusion_hit_rate), p.fused_hits + " 次融合命中"],
      ["暴露通信 / 单步", fmtRatioPct(p.exposed_comm_ratio), "通信重叠 " + fmtRatioPct(p.comm_overlap_ratio)],
      ["分配峰值", fmtBytesToGiB(p.memory.peak_allocated_bytes),
       "预留 " + fmtBytesToGiB(p.memory.peak_reserved_bytes) + (p.memory.oom ? " · OOM" : "")],
      ["隐式同步 / 静默回退", p.implicit_syncs.length + " / " + p.silent_fallbacks.length,
       warnings.length ? warnings.slice(0, 2).join(" · ") : "未检测到异常"]
    ];
    rows.forEach(function (row) {
      grid.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-label", text: row[0] }),
        el("strong", { className: "kpi-value", text: row[1] }),
        el("span", { className: "kpi-sub", text: row[2] })
      ]));
    });
  }

  function populateTrialDropdown(snapshot) {
    var sel = byId("select-trial-id");
    var ovSel = byId("tl-overlay-trial");
    clearNode(sel);
    clearNode(ovSel);
    sel.appendChild(el("option", { value: "", text: "默认选中 Trial" }));
    ovSel.appendChild(el("option", { value: "", text: "无参照叠放" }));

    var seen = {};
    if (snapshot.trial_id) {
      seen[snapshot.trial_id] = true;
      sel.appendChild(el("option", {
        value: snapshot.trial_id,
        text: snapshot.trial_id + " (当前)"
      }));
    }
    var pts = snapshot.frontier || [];
    for (var i = 0; i < pts.length; i += 1) {
      var tid = pts[i].trial_id;
      if (!seen[tid]) {
        seen[tid] = true;
        sel.appendChild(el("option", {
          value: tid,
          text: tid + " [" + pts[i].level + " · gen " + pts[i].generation + "]"
        }));
      }
      if (tid !== snapshot.trial_id) {
        ovSel.appendChild(el("option", {
          value: tid,
          text: "叠放对照: " + tid + " (" + pts[i].level + ")"
        }));
      }
    }
    sel.value = snapshot.trial_id || "";
    ovSel.value = studioState.overlayTrialId || "";
  }

  /* ================= 视图一: FSIR 五层图、门禁拒绝与 HGR 检索 ================= */
  function buildLayerItems(fsir) {
    var map = { sched: [], parallel: [], graph: [], comm: [], kir: [] };
    if (!fsir) {
      return map;
    }
    var sc = fsir.sched;
    map.sched.push({
      id: "sched",
      label: sc.schedule + " · accum=" + sc.accum,
      sub: "micro=" + sc.micro_tokens + " · " + sc.dtype + " · recompute=" + sc.recompute,
      detail: sc
    });
    for (var s = 0; s < sc.pipeline_stages.length; s += 1) {
      map.sched.push({
        id: "stage_" + s,
        label: "PP Stage " + s,
        sub: "layers=[" + sc.pipeline_stages[s].join(",") + "]",
        detail: { stage: s, layers: sc.pipeline_stages[s] }
      });
    }

    var pa = fsir.parallel;
    map.parallel.push({
      id: "parallel",
      label: "W=" + pa.world_size + " · mesh=" + pa.mesh,
      sub: "DP=" + (pa.dp_shard * pa.dp_replicate) + " TP=" + pa.tp + " PP=" + pa.pp + " CP=" + pa.cp + " EP=" + pa.ep,
      detail: pa
    });
    for (var g = 0; g < pa.groups.length; g += 1) {
      var grp = pa.groups[g];
      map.parallel.push({
        id: grp.id,
        label: grp.id + " (" + grp.axis + ")",
        sub: "ranks=" + grp.ranks.length + " [" + grp.ranks.slice(0, 4).join(",") + (grp.ranks.length > 4 ? "..." : "") + "]",
        detail: grp
      });
    }

    var gr = fsir.graph;
    for (var n = 0; n < gr.nodes.length; n += 1) {
      var nd = gr.nodes[n];
      map.graph.push({
        id: nd.id,
        label: nd.id + " [" + nd.phase + "]",
        sub: nd.stream + " → ref:" + nd.ref + " (" + nd.repeat + ")",
        detail: nd
      });
    }
    if (!map.graph.length) {
      map.graph.push({
        id: "graph",
        label: gr.mode + " / " + gr.backend,
        sub: "ep_overlap=" + gr.ep_overlap,
        detail: gr
      });
    }

    var cm = fsir.comm;
    for (var c = 0; c < cm.ops.length; c += 1) {
      var op = cm.ops[c];
      map.comm.push({
        id: op.id,
        label: op.id + " · " + op.kind,
        sub: op.engine + " · " + op.algorithm + " · " + fmtBytesToGiB(op.bytes),
        detail: op
      });
    }
    if (!map.comm.length) {
      map.comm.push({
        id: "comm",
        label: "dispatcher=" + cm.dispatcher,
        sub: "无显式集合通信算子",
        detail: cm
      });
    }

    for (var k = 0; k < fsir.kir.length; k += 1) {
      var kr = fsir.kir[k];
      map.kir.push({
        id: kr.id,
        label: kr.id + " (" + kr.op + ")",
        sub: "internal_comm=" + (kr.internal_comm.length ? kr.internal_comm.join(",") : "无"),
        detail: kr
      });
    }
    return map;
  }

  function renderGraph(snapshot) {
    var svg = byId("graph-svg");
    var toggleBar = byId("layer-toggle-bar");
    var inspector = byId("graph-inspector");
    clearNode(svg);
    clearNode(toggleBar);

    for (var li = 0; li < CONTRACT_LAYERS.length; li += 1) {
      (function (layerName) {
        var collapsed = Boolean(studioState.collapsedLayers[layerName]);
        var btn = el("button", {
          type: "button",
          className: "btn btn-chip" + (collapsed ? "" : " active"),
          text: (collapsed ? "[展开] " : "[折叠] ") + LAYER_LABELS[layerName]
        });
        btn.addEventListener("click", function () {
          studioState.collapsedLayers[layerName] = !studioState.collapsedLayers[layerName];
          renderGraph(snapshot);
        });
        toggleBar.appendChild(btn);
      })(CONTRACT_LAYERS[li]);
    }

    if (!snapshot || snapshot.state === "empty" || !snapshot.fsir) {
      svg.appendChild(svgEl(svg, "rect", { x: 12, y: 12, width: 856, height: 396, rx: 10, fill: "#0b1324", stroke: "#233457" }));
      svg.appendChild(svgEl(svg, "text", { x: 440, y: 195, fill: "#94a3b8", "text-anchor": "middle", "font-size": "14" },
        "空态待命：尚未提交训练运行快照，无 FSIR 五层图可展示"));
      svg.appendChild(svgEl(svg, "text", { x: 440, y: 222, fill: "#64748b", "text-anchor": "middle", "font-size": "12" },
        "请通过 CLI 执行 train-evolve --run-id ms17 或 tt23 提交快照后刷新"));
      clearNode(inspector);
      inspector.appendChild(el("div", { className: "inspector-title", text: "节点/约束检查器" }));
      inspector.appendChild(el("div", { text: "无选中对象。所有五层契约键已就绪: " + CONTRACT_LAYERS.join(", ") }));
      renderIssuesAndHgrPanel(snapshot);
      return;
    }

    var fsir = snapshot.fsir;
    var issueRefs = {};
    var issueLayers = {};
    var issues = (snapshot.issues && snapshot.issues.length) ? snapshot.issues :
      (snapshot.result && snapshot.result.issues ? snapshot.result.issues : []);
    for (var ii = 0; ii < issues.length; ii += 1) {
      issueLayers[issues[ii].layer] = true;
      for (var r = 0; r < issues[ii].refs.length; r += 1) {
        issueRefs[issues[ii].refs[r]] = issues[ii];
      }
    }

    var layerItems = buildLayerItems(fsir);
    var coords = {};
    var laneY = 14;

    for (var idx = 0; idx < CONTRACT_LAYERS.length; idx += 1) {
      var lname = CONTRACT_LAYERS[idx];
      var isCollapsed = Boolean(studioState.collapsedLayers[lname]);
      var laneH = isCollapsed ? 34 : 74;
      var color = LAYER_COLORS[lname];
      var hasLayerIssue = Boolean(issueLayers[lname]);

      svg.appendChild(svgEl(svg, "rect", {
        x: 10,
        y: laneY,
        width: 860,
        height: laneH,
        rx: 7,
        fill: "#0c1528",
        stroke: hasLayerIssue ? "#f43f5e" : "#1e2f50",
        "stroke-width": hasLayerIssue ? "1.8" : "1"
      }));
      svg.appendChild(svgEl(svg, "rect", {
        x: 10,
        y: laneY,
        width: 6,
        height: laneH,
        rx: 3,
        fill: color
      }));
      svg.appendChild(svgEl(svg, "text", {
        x: 24,
        y: laneY + 21,
        fill: color,
        "font-size": "12",
        "font-weight": "700"
      }, LAYER_LABELS[lname]));

      if (isCollapsed) {
        coords[lname] = { x: 210, y: laneY + 17 };
        svg.appendChild(svgEl(svg, "text", {
          x: 175,
          y: laneY + 21,
          fill: "#768bad",
          "font-size": "11.5"
        }, "已折叠 (" + layerItems[lname].length + " 项节点)"));
      } else {
        var items = layerItems[lname];
        var perRow = 5;
        if (items.length > perRow) {
          var offset = studioState.layerOffsets[lname] || 0;
          if (offset >= items.length) offset = 0;
          (function (key, start, total) {
            var pages = el("select", {className: "select-compact"});
            pages.setAttribute("aria-label", LAYER_LABELS[key] + "节点范围");
            for (var p = 0; p < total; p += perRow) {
              var option = document.createElement("option");
              option.value = String(p);
              option.textContent = key + " " + (p+1) + "–" + Math.min(total, p+perRow) + " / " + total;
              pages.appendChild(option);
            }
            pages.value = String(start);
            pages.addEventListener("change", function () {
              studioState.layerOffsets[key] = Number(pages.value);
              renderGraph(snapshot);
            });
            toggleBar.appendChild(pages);
          })(lname, offset, items.length);
          items = items.slice(offset, offset + perRow);
        }
        var startX = 160;
        var gapX = Math.min(140, Math.floor(700 / Math.max(1, items.length)));
        var boxW = Math.max(92, gapX - 10);
        coords[lname] = { x: 90, y: laneY + 37 };

        for (var m = 0; m < items.length; m += 1) {
          (function (item, lKey, nx, ny, bw) {
            var flagged = Boolean(issueRefs[item.id]);
            var gNode = svgEl(svg, "g", {
              class: "svg-interactive",
              tabindex: "0",
              role: "button",
              "aria-label": lKey + " 节点 " + item.id
            });
            gNode.appendChild(svgEl(svg, "title", {}, item.label + " · " + item.sub));
            gNode.appendChild(svgEl(svg, "rect", {
              x: nx,
              y: ny,
              width: bw,
              height: 46,
              rx: 6,
              fill: flagged ? "#3b0f1e" : "#13203b",
              stroke: flagged ? "#fb7185" : LAYER_COLORS[lKey],
              "stroke-width": flagged ? "2" : "1.2"
            }));
            gNode.appendChild(svgEl(svg, "text", {
              x: nx + 7,
              y: ny + 18,
              fill: "#f1f5f9",
              "font-size": "11",
              "font-weight": "700"
            }, item.label.replace(/^(n|kir|op)_s0_/, "")));
            gNode.appendChild(svgEl(svg, "text", {
              x: nx + 7,
              y: ny + 35,
              fill: "#94a3b8",
              "font-size": "10"
            }, item.sub));

            var activate = function () {
              studioState.selectedGraphItem = { kind: "node", layer: lKey, item: item, issue: issueRefs[item.id] || null };
              renderGraphInspector(inspector, fsir);
            };
            gNode.addEventListener("click", activate);
            gNode.addEventListener("keydown", function (ev) {
              if (ev.key === "Enter" || ev.key === " ") {
                ev.preventDefault();
                activate();
              }
            });
            svg.appendChild(gNode);
            gNode.querySelectorAll("text").forEach(function (label) {
              var raw = label.textContent;
              var limit = Math.min(17, raw.length);
              do {
                label.textContent = raw.slice(0, limit) + (limit < raw.length ? "…" : "");
                limit -= 1;
              } while (limit > 1 && label.getComputedTextLength() > bw - 14);
            });
            coords[item.id] = { x: nx + bw / 2, y: ny + 23 };
          })(items[m], lname, startX + m * gapX, laneY + 14, boxW);
        }
      }
      laneY += laneH + 8;
    }

    /* 绘制 Graph 节点间执行依赖边 + Node->Ref 绑定边 + 跨层约束 Edges */
    for (var gn = 0; gn < fsir.graph.nodes.length; gn += 1) {
      var gItem = fsir.graph.nodes[gn];
      var dstPt = coords[gItem.id];
      if (dstPt && gItem.ref && coords[gItem.ref]) {
        var refPt = coords[gItem.ref];
        svg.appendChild(svgEl(svg, "line", {
          x1: dstPt.x,
          y1: dstPt.y + 18,
          x2: refPt.x,
          y2: refPt.y - 18,
          stroke: "#475569",
          "stroke-dasharray": "3,3",
          "stroke-width": "1.2"
        }));
      }
      for (var dp = 0; dp < gItem.deps.length; dp += 1) {
        var srcPt = coords[gItem.deps[dp]];
        if (srcPt && dstPt) {
          var midY = dstPt.y - 26;
          var dPath = "M " + srcPt.x + " " + (srcPt.y - 16) +
            " Q " + ((srcPt.x + dstPt.x) / 2) + " " + midY +
            " " + dstPt.x + " " + (dstPt.y - 16);
          svg.appendChild(svgEl(svg, "path", {
            d: dPath,
            fill: "none",
            stroke: "#c084fc",
            "stroke-width": "1.4",
            opacity: "0.8"
          }));
        }
      }
    }

    for (var ei = 0; ei < fsir.edges.length; ei += 1) {
      (function (edge) {
        var s = coords[edge.src];
        var t = coords[edge.dst];
        if (!s || !t) {
          return;
        }
        var edgeColor = edge.kind === "excludes" || edge.kind === "invalidates" ? "#fb7185" :
          edge.kind === "fuses" ? "#34d399" : "#38bdf8";
        var line = svgEl(svg, "path", {
          d: "M " + s.x + " " + s.y + " C " + s.x + " " + ((s.y + t.y) / 2) + ", " +
            t.x + " " + ((s.y + t.y) / 2) + ", " + t.x + " " + t.y,
          fill: "none",
          stroke: edgeColor,
          "stroke-width": "2",
          class: "svg-interactive"
        });
        line.addEventListener("click", function () {
          studioState.selectedGraphItem = { kind: "edge", edge: edge };
          renderGraphInspector(inspector, fsir);
        });
        svg.appendChild(line);
      })(fsir.edges[ei]);
    }

    // Keep node labels on top of crossing edges.
    svg.querySelectorAll("g.svg-interactive").forEach(function (node) { svg.appendChild(node); });
    renderGraphInspector(inspector, fsir);
    renderIssuesAndHgrPanel(snapshot);
  }

  function renderGraphInspector(inspector, fsir) {
    clearNode(inspector);
    var sel = studioState.selectedGraphItem;
    if (!sel) {
      inspector.appendChild(el("div", {
        className: "inspector-title",
        text: "FSIR 摘要 · 模型=" + fsir.workload.model + " · 层数=" + fsir.workload.layers +
          " · step_tokens=" + fsir.workload.step_tokens + " · 约束边=" + fsir.edges.length
      }));
      inspector.appendChild(el("div", {
        text: "点击上方 SVG 图中的任意节点或跨层约束边，可查看精确参数、Megakernel 通信折叠归属与门禁规则锚点。"
      }));
      return;
    }
    if (sel.kind === "edge") {
      inspector.appendChild(el("div", {
        className: "inspector-title",
        text: "跨层约束边 · " + sel.edge.src + " —[" + sel.edge.kind + "]→ " + sel.edge.dst
      }));
      inspector.appendChild(el("div", {
        className: "mono",
        text: "白名单谓词规则 rule=" + sel.edge.rule
      }));
      return;
    }
    inspector.appendChild(el("div", {
      className: "inspector-title",
      text: LAYER_LABELS[sel.layer] + " · 节点 " + sel.item.id
    }));
    inspector.appendChild(el("div", {
      className: "mono",
      text: JSON.stringify(sel.item.detail)
    }));
    if (sel.issue) {
      inspector.appendChild(el("div", {
        className: "code-chip chip-warn",
        text: "门禁告警: " + sel.issue.code + " · rule=" + sel.issue.rule +
          (sel.issue.lesson_id ? (" · 教训=" + sel.issue.lesson_id) : "")
      }));
    }
  }

  function renderIssuesAndHgrPanel(snapshot) {
    var issuesBox = byId("issues-container");
    var retMeta = byId("retrieval-summary");
    var retSvg = byId("retrieval-svg");
    var retHits = byId("retrieval-hits");
    clearNode(issuesBox);
    clearNode(retMeta);
    clearNode(retSvg);
    clearNode(retHits);

    var issues = snapshot && snapshot.issues ? snapshot.issues : [];
    if (!issues.length) {
      issuesBox.appendChild(el("div", {
        className: "empty-notice",
        text: snapshot && snapshot.state !== "empty"
          ? "当前候选通过静态与动态门禁检查，无结构化拒绝见证 (0 issues)。"
          : "空态：暂无门禁拒绝或告警记录。"
      }));
    } else {
      var tbl = el("table", { className: "data-table" });
      tbl.appendChild(el("thead", null, [
        el("tr", null, [
          el("th", { text: "错误码" }),
          el("th", { text: "层" }),
          el("th", { text: "规则" }),
          el("th", { text: "引用对象 / Ranks" }),
          el("th", { text: "关联教训" })
        ])
      ]));
      var tbody = el("tbody");
      for (var i = 0; i < issues.length; i += 1) {
        (function (iss) {
          var tr = el("tr", { className: "row-clickable" }, [
            el("td", null, [el("span", { className: "code-chip chip-warn", text: iss.code })]),
            el("td", { className: "mono", text: iss.layer }),
            el("td", { className: "mono", text: iss.rule }),
            el("td", { className: "mono", text: iss.refs.join(",") + " | ranks=[" + iss.ranks.join(",") + "]" }),
            el("td", { className: "mono", text: iss.lesson_id || "--" })
          ]);
          tr.addEventListener("click", function () {
            studioState.collapsedLayers[iss.layer] = false;
            renderGraph(snapshot);
          });
          tbody.appendChild(tr);
        })(issues[i]);
      }
      tbl.appendChild(tbody);
      issuesBox.appendChild(tbl);
    }

    var ret = snapshot ? snapshot.retrieval : null;
    if (!ret) {
      retMeta.appendChild(el("span", { text: "当前 Trial 无关联 Tango-HGR 检索快照记录。" }));
      retSvg.appendChild(svgEl(retSvg, "text", {
        x: 230, y: 90, fill: "#64748b", "text-anchor": "middle", "font-size": "12"
      }, "暂无四通道检索命中分布"));
      return;
    }

    retMeta.appendChild(el("span", { className: "meta-pill", text: "框架=" + ret.query.framework }));
    retMeta.appendChild(el("span", { className: "meta-pill", text: "层过滤=" + (ret.query.layer || "全层") }));
    retMeta.appendChild(el("span", { className: "meta-pill", text: "多样性=" + fmtRatioPct(ret.diversity) }));
    retMeta.appendChild(el("span", { className: "meta-pill", text: "检索耗时=" + fmtNsToMs(ret.latency_ns) }));
    if (ret.guard_ids && ret.guard_ids.length) {
      retMeta.appendChild(el("span", {
        className: "code-chip chip-warn",
        text: "强制守卫: " + ret.guard_ids.join(", ")
      }));
    }

    var hits = ret.hits || [];
    if (!hits.length) {
      retSvg.appendChild(svgEl(retSvg, "text", {
        x: 230, y: 90, fill: "#64748b", "text-anchor": "middle", "font-size": "12"
      }, "检索返回 0 条命中原子"));
      return;
    }

    /* 绘制 HGR 四通道得分分解 SVG (bm25f / hw_cosine / ucb / coupling) */
    var maxScore = 0.001;
    for (var hi = 0; hi < hits.length && hi < 5; hi += 1) {
      var sumCh = hits[hi].bm25f + hits[hi].hw_cosine + hits[hi].ucb + hits[hi].coupling;
      if (sumCh > maxScore) {
        maxScore = sumCh;
      }
    }
    var chColors = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24"];
    var chLabels = ["BM25F(0.36)", "硬件余弦(0.18)", "同桶UCB(0.26)", "跨层耦合(0.20)"];
    for (var cl = 0; cl < 4; cl += 1) {
      retSvg.appendChild(svgEl(retSvg, "rect", { x: 110 + cl * 86, y: 6, width: 9, height: 9, rx: 2, fill: chColors[cl] }));
      retSvg.appendChild(svgEl(retSvg, "text", { x: 122 + cl * 86, y: 14, fill: "#94a3b8", "font-size": "9.5" }, chLabels[cl]));
    }
    for (var hj = 0; hj < hits.length && hj < 5; hj += 1) {
      var h = hits[hj];
      var rowY = 28 + hj * 27;
      retSvg.appendChild(svgEl(retSvg, "text", {
        x: 8, y: rowY + 13, fill: "#e2e8f0", "font-size": "10.5"
      }, h.atom_id.slice(0, 16)));
      var vals = [h.bm25f, h.hw_cosine, h.ucb, h.coupling];
      var curX = 122;
      for (var cIdx = 0; cIdx < 4; cIdx += 1) {
        var segW = Math.max(1, (vals[cIdx] / maxScore) * 265);
        retSvg.appendChild(svgEl(retSvg, "rect", {
          x: curX, y: rowY + 2, width: segW, height: 15, fill: chColors[cIdx]
        }));
        curX += segW;
      }
      retSvg.appendChild(svgEl(retSvg, "text", {
        x: 400, y: rowY + 13, fill: "#bae6fd", "font-size": "10"
      }, h.score.toFixed(3)));
    }

    var hTbl = el("table", { className: "data-table" });
    hTbl.appendChild(el("thead", null, [
      el("tr", null, [
        el("th", { text: "知识原子" }),
        el("th", { text: "层 / 成熟度" }),
        el("th", { text: "总分 (惩罚)" }),
        el("th", { text: "教训 / 来源锚点" })
      ])
    ]));
    var hBody = el("tbody");
    for (var hk = 0; hk < hits.length; hk += 1) {
      var item = hits[hk];
      var srcText = item.sources && item.sources.length
        ? (item.sources[0].repo + ":" + item.sources[0].path + ":" + item.sources[0].line)
        : "--";
      hBody.appendChild(el("tr", null, [
        el("td", { className: "mono", text: item.atom_id }),
        el("td", { className: "mono", text: item.layer + " · " + item.maturity }),
        el("td", { className: "mono", text: item.score.toFixed(3) + " (×" + item.penalty.toFixed(2) + ")" }),
        el("td", { className: "mono", text: (item.lesson_ids.join(",") || "无教训") + " | " + srcText })
      ]));
    }
    hTbl.appendChild(hBody);
    retHits.appendChild(hTbl);
  }

  /* ================= 视图二: 多平面拓扑与计算-通信重叠时间线 ================= */
  function syncTimelineFilterOptions(events, topo) {
    var netSel = byId("tl-netlayer");
    var rankSel = byId("tl-rank");
    var streamSel = byId("tl-stream");
    var groupSel = byId("tl-group");

    var prevNet = netSel.value;
    var prevRank = rankSel.value;
    var prevStream = streamSel.value;
    var prevGroup = groupSel.value;

    var nets = {};
    var ranks = {};
    var streams = {};
    var groups = {};

    if (topo && topo.planes) {
      for (var p = 0; p < topo.planes.length; p += 1) {
        nets[String(topo.planes[p].netlayer)] = true;
      }
    }
    for (var i = 0; i < events.length; i += 1) {
      var ev = events[i];
      ranks[String(ev.rank)] = true;
      streams[ev.stream] = true;
      if (ev.netlayer !== null && ev.netlayer !== undefined) {
        nets[String(ev.netlayer)] = true;
      }
      if (ev.group_id) {
        groups[ev.group_id] = true;
      }
    }

    function refill(sel, placeholder, bag, prev) {
      clearNode(sel);
      sel.appendChild(el("option", { value: "", text: placeholder }));
      var ks = Object.keys(bag).sort();
      for (var idx = 0; idx < ks.length; idx += 1) {
        sel.appendChild(el("option", { value: ks[idx], text: ks[idx] }));
      }
      if (prev && bag[prev]) {
        sel.value = prev;
      }
    }

    refill(netSel, "全部 netlayer", nets, prevNet);
    refill(rankSel, "全部 Rank", ranks, prevRank);
    refill(streamSel, "全部 Stream", streams, prevStream);
    refill(groupSel, "全部 Group", groups, prevGroup);
  }

  function renderTopologyStrip(topo) {
    var strip = byId("topology-strip");
    clearNode(strip);
    if (!topo) {
      strip.appendChild(el("div", { className: "topo-plane-card", text: "拓扑平面: 尚未加载拓扑快照" }));
      return;
    }
    strip.appendChild(el("div", {
      className: "topo-plane-card",
      text: "拓扑 " + topo.topology_id + " · 架构=" + topo.arch + " · W=" + topo.world_size +
        " · HBM容量=" + fmtBytesToGiB(topo.hbm_bytes) + " · HBM带宽=" + fmtBytesToGiB(topo.hbm_bytes_s) + "/s"
    }));
    for (var i = 0; i < topo.planes.length; i += 1) {
      var pl = topo.planes[i];
      strip.appendChild(el("div", {
        className: "topo-plane-card mono",
        text: "Plane#" + pl.netlayer + " [" + pl.kind + "] dims=[" + pl.dims.join("×") +
          "] group=" + pl.group_size + " alpha=" + pl.alpha_ns + "ns BW=" + fmtBytesToGiB(pl.bytes_s) +
          "/s (" + pl.sharing + ")" + (pl.disabled_pairs.length ? (" 断路=" + pl.disabled_pairs.length) : "")
      }));
    }
  }

  function computeRankOverlapBands(events) {
    var byRank = {};
    for (var i = 0; i < events.length; i += 1) {
      var e = events[i];
      if (!byRank[e.rank]) {
        byRank[e.rank] = { compute: [], comm: [] };
      }
      if (e.kind === "compute") {
        byRank[e.rank].compute.push(e);
      } else if (e.kind === "comm") {
        byRank[e.rank].comm.push(e);
      }
    }
    var overlaps = {};
    var rkKeys = Object.keys(byRank);
    for (var r = 0; r < rkKeys.length; r += 1) {
      var rk = rkKeys[r];
      var compList = byRank[rk].compute;
      var commList = byRank[rk].comm;
      overlaps[rk] = [];
      for (var a = 0; a < commList.length; a += 1) {
        for (var b = 0; b < compList.length; b += 1) {
          var s = Math.max(commList[a].start_ns, compList[b].start_ns);
          var t = Math.min(commList[a].end_ns, compList[b].end_ns);
          if (t > s) {
            overlaps[rk].push({ start_ns: s, end_ns: t });
          }
        }
      }
    }
    return overlaps;
  }

  function renderTimeline(snapshot) {
    var svg = byId("timeline-svg");
    var inspector = byId("timeline-inspector");
    var tableWrap = byId("timeline-table-wrap");
    var moreBtn = byId("btn-tl-more");
    clearNode(svg);
    clearNode(inspector);
    clearNode(tableWrap);

    var topo = snapshot ? snapshot.topology : null;
    renderTopologyStrip(topo);

    var allEvents = studioState.timelineEvents || [];
    moreBtn.className = studioState.timelineCursor ? "btn btn-ghost" : "btn btn-ghost hidden";

    if (!snapshot || snapshot.state === "empty" || !allEvents.length) {
      svg.appendChild(svgEl(svg, "rect", { x: 10, y: 10, width: 940, height: 300, rx: 8, fill: "#0b1324", stroke: "#223457" }));
      svg.appendChild(svgEl(svg, "text", { x: 480, y: 162, fill: "#94a3b8", "text-anchor": "middle", "font-size": "13.5" },
        snapshot && snapshot.state !== "empty"
          ? "当前候选无执行时间线事件 (例如 V0 静态门禁拒绝候选不产生动态 trace)"
          : "空态待命：尚未装载任何训练步事件时间线"));
      inspector.appendChild(el("div", { className: "inspector-title", text: "时间线事件与瓶颈链路详情" }));
      inspector.appendChild(el("div", { text: "暂无事件可供检视。" }));
      return;
    }

    var fNet = byId("tl-netlayer").value;
    var fRank = byId("tl-rank").value;
    var fStream = byId("tl-stream").value;
    var fGroup = byId("tl-group").value;
    var startRaw = byId("tl-start").value;
    var endRaw = byId("tl-end").value;
    var mode = byId("tl-mode").value;

    var minStart = allEvents[0].start_ns;
    var maxEnd = allEvents[0].end_ns;
    for (var m = 1; m < allEvents.length; m += 1) {
      if (allEvents[m].start_ns < minStart) {
        minStart = allEvents[m].start_ns;
      }
      if (allEvents[m].end_ns > maxEnd) {
        maxEnd = allEvents[m].end_ns;
      }
    }

    var viewStart = startRaw !== "" ? Math.max(0, Number(startRaw)) : minStart;
    var viewEnd = endRaw !== "" ? Math.max(viewStart + 1, Number(endRaw)) : Math.max(viewStart + 1, maxEnd);

    var visible = [];
    for (var i = 0; i < allEvents.length; i += 1) {
      var ev = allEvents[i];
      if (ev.end_ns <= viewStart || ev.start_ns >= viewEnd) {
        continue;
      }
      if (fNet !== "" && String(ev.netlayer) !== fNet) {
        continue;
      }
      if (fRank !== "" && String(ev.rank) !== fRank) {
        continue;
      }
      if (fStream !== "" && ev.stream !== fStream) {
        continue;
      }
      if (fGroup !== "" && ev.group_id !== fGroup) {
        continue;
      }
      visible.push(ev);
    }

    if (!visible.length) {
      svg.appendChild(svgEl(svg, "text", { x: 480, y: 160, fill: "#94a3b8", "text-anchor": "middle", "font-size": "13" },
        "当前筛选条件或可见区间 [" + viewStart + ", " + viewEnd + ") 内无匹配事件"));
      inspector.appendChild(el("div", { text: "请放宽平面/Rank/时间窗口筛选条件。" }));
      return;
    }

    /* 构造泳道：大图可先按通信域聚合，或展开 Rank×Stream 明细 */
    var laneOrder = [];
    var laneMap = {};
    for (var v = 0; v < visible.length; v += 1) {
      var item = visible[v];
      var laneKey = mode === "domain"
        ? (item.group_id ? ("通信域 " + item.group_id) : ("计算阶段 · Stream " + item.stream))
        : ("Rank " + item.rank + " · " + item.stream);
      if (!laneMap[laneKey]) {
        laneMap[laneKey] = [];
        laneOrder.push(laneKey);
      }
      laneMap[laneKey].push(item);
    }
    laneOrder = laneOrder.slice(0, 14);

    var padL = 148;
    var plotW = 790;
    var rowH = 22;
    var totalH = Math.max(160, 44 + laneOrder.length * rowH + 22);
    svg.setAttribute("viewBox", "0 0 960 " + totalH);

    var spanNs = Math.max(1, viewEnd - viewStart);
    function xOf(ns) {
      var clamped = Math.max(viewStart, Math.min(viewEnd, ns));
      return padL + ((clamped - viewStart) / spanNs) * plotW;
    }

    /* 时间刻度网格 */
    for (var tk = 0; tk <= 5; tk += 1) {
      var tickNs = viewStart + (spanNs * tk) / 5;
      var tx = padL + (plotW * tk) / 5;
      svg.appendChild(svgEl(svg, "line", { x1: tx, y1: 24, x2: tx, y2: totalH - 14, stroke: "#1b2945", "stroke-width": "1" }));
      svg.appendChild(svgEl(svg, "text", { x: tx, y: 16, fill: "#768bad", "text-anchor": "middle", "font-size": "10" }, fmtNsToMs(Math.round(tickNs))));
    }

    var overlapsByRank = computeRankOverlapBands(visible);
    var planeById = {};
    if (topo && topo.planes) {
      for (var pi = 0; pi < topo.planes.length; pi += 1) {
        planeById[topo.planes[pi].netlayer] = topo.planes[pi];
      }
    }

    function showEventDetail(evObj, residualRatio) {
      clearNode(inspector);
      var plane = (evObj.netlayer !== null && evObj.netlayer !== undefined) ? planeById[evObj.netlayer] : null;
      var planeDesc = plane
        ? ("瓶颈平面 Plane#" + plane.netlayer + " (" + plane.kind + ", BW=" + fmtBytesToGiB(plane.bytes_s) + "/s, alpha=" + plane.alpha_ns + "ns)")
        : "本地计算/无网络平面占用";
      inspector.appendChild(el("div", {
        className: "inspector-title",
        text: "事件 " + evObj.event_id + " · 节点=" + evObj.node_id + " · Rank " + evObj.rank + " · " + evObj.kind
      }));
      inspector.appendChild(el("div", {
        className: "mono",
        text: "区间=[" + evObj.start_ns + ", " + evObj.end_ns + ") ns (跨度 " + fmtNsToMs(evObj.end_ns - evObj.start_ns) +
          ") | HBM水位=" + fmtBytesToGiB(evObj.hbm_bytes) + " | 通信字节=" + fmtBytesToGiB(evObj.bytes)
      }));
      inspector.appendChild(el("div", {
        className: "mono",
        text: planeDesc + " | 前驱=[" + (evObj.predecessors.join(", ") || "无") + "]" +
          (residualRatio !== null ? (" | 对照残差=" + fmtRatioPct(residualRatio)) : "")
      }));
    }

    var kindFill = { compute: "#3b82f6", comm: "#f59e0b", bubble: "#64748b", other: "#a855f7" };
    var residualAlerts = 0;

    for (var li = 0; li < laneOrder.length; li += 1) {
      var lName = laneOrder[li];
      var ry = 30 + li * rowH;
      svg.appendChild(svgEl(svg, "rect", { x: 8, y: ry, width: 942, height: rowH - 3, rx: 3, fill: li % 2 === 0 ? "#0c1426" : "#0f1930" }));
      svg.appendChild(svgEl(svg, "text", { x: 14, y: ry + 13, fill: "#cbd5e1", "font-size": "10.5" }, lName.slice(0, 20)));

      var laneEvents = laneMap[lName];
      for (var ei = 0; ei < laneEvents.length; ei += 1) {
        (function (evItem, yPos) {
          var x1 = xOf(evItem.start_ns);
          var x2 = xOf(evItem.end_ns);
          var bw = Math.max(3, x2 - x1);

          var refKey = evItem.node_id + "::" + evItem.rank;
          var refEv = studioState.overlayEventsByNode[refKey] || studioState.overlayEventsByNode[evItem.event_id] || null;
          var residual = null;
          if (refEv) {
            var curDur = evItem.end_ns - evItem.start_ns;
            var refDur = Math.max(1, refEv.end_ns - refEv.start_ns);
            residual = Math.abs(curDur - refDur) / refDur;
            if (residual > 0.15) {
              residualAlerts += 1;
            }
            var rx1 = xOf(refEv.start_ns);
            var rx2 = xOf(refEv.end_ns);
            svg.appendChild(svgEl(svg, "rect", {
              x: rx1,
              y: yPos + 1,
              width: Math.max(2, rx2 - rx1),
              height: 5,
              fill: "none",
              stroke: "#e2e8f0",
              "stroke-dasharray": "2,2"
            }));
          }

          var bar = svgEl(svg, "rect", {
            x: x1,
            y: yPos + 3,
            width: bw,
            height: rowH - 9,
            rx: 2,
            fill: kindFill[evItem.kind] || "#38bdf8",
            stroke: (residual !== null && residual > 0.15) ? "#f43f5e" : "none",
            "stroke-width": (residual !== null && residual > 0.15) ? "2" : "0",
            class: "svg-interactive",
            tabindex: "0"
          });
          bar.addEventListener("mouseenter", function () { showEventDetail(evItem, residual); });
          bar.addEventListener("click", function () { showEventDetail(evItem, residual); });
          bar.addEventListener("focus", function () { showEventDetail(evItem, residual); });
          svg.appendChild(bar);
        })(laneEvents[ei], ry);
      }

      /* 同 Rank 通信泳道上叠加绿色计算×通信掩蔽高亮条 */
      if (mode === "rank" && laneEvents.length && laneEvents[0].kind === "comm") {
        var rkId = String(laneEvents[0].rank);
        var ovs = overlapsByRank[rkId] || [];
        for (var oi = 0; oi < ovs.length; oi += 1) {
          var ox1 = xOf(ovs[oi].start_ns);
          var ox2 = xOf(ovs[oi].end_ns);
          if (ox2 > ox1) {
            svg.appendChild(svgEl(svg, "rect", {
              x: ox1,
              y: ry + rowH - 7,
              width: Math.max(2, ox2 - ox1),
              height: 3.5,
              fill: "#10b981"
            }));
          }
        }
      }
    }

    showEventDetail(visible[0], null);
    if (studioState.overlayTrialId) {
      inspector.appendChild(el("div", {
        className: residualAlerts ? "code-chip chip-warn" : "code-chip",
        text: "叠放对照 Trial=" + studioState.overlayTrialId + " · 残差 >15% 事件数: " + residualAlerts
      }));
    }

    /* 可读事件明细表 */
    var tbl = el("table", { className: "data-table" });
    tbl.appendChild(el("thead", null, [
      el("tr", null, [
        el("th", { text: "事件 ID" }),
        el("th", { text: "Rank / Stream" }),
        el("th", { text: "类型" }),
        el("th", { text: "区间 (ns)" }),
        el("th", { text: "HBM / 载荷" })
      ])
    ]));
    var tb = el("tbody");
    for (var ti = 0; ti < visible.length && ti < 40; ti += 1) {
      (function (rowEv) {
        var tr = el("tr", { className: "row-clickable" }, [
          el("td", { className: "mono", text: rowEv.event_id }),
          el("td", { className: "mono", text: "R" + rowEv.rank + " / " + rowEv.stream }),
          el("td", { text: rowEv.kind + (rowEv.netlayer !== null ? (" (L" + rowEv.netlayer + ")") : "") }),
          el("td", { className: "mono", text: "[" + rowEv.start_ns + ", " + rowEv.end_ns + ")" }),
          el("td", { className: "mono", text: fmtBytesToGiB(rowEv.hbm_bytes) + " / " + fmtBytesToGiB(rowEv.bytes) })
        ]);
        tr.addEventListener("click", function () { showEventDetail(rowEv, null); });
        tb.appendChild(tr);
      })(visible[ti]);
    }
    tbl.appendChild(tb);
    tableWrap.appendChild(tbl);
  }

  /* ================= 视图三: Pareto 前沿与五层信用归因 ================= */
  function renderFrontier(snapshot) {
    var fSvg = byId("frontier-svg");
    var fWrap = byId("frontier-table-wrap");
    var cSvg = byId("credits-svg");
    var cWrap = byId("credits-table-wrap");
    clearNode(fSvg);
    clearNode(fWrap);
    clearNode(cSvg);
    clearNode(cWrap);

    byId("btn-fr-more").className = studioState.frontierCursor ? "btn btn-ghost" : "btn btn-ghost hidden";
    byId("btn-cr-more").className = studioState.creditsCursor ? "btn btn-ghost" : "btn btn-ghost hidden";

    var levelFilter = byId("fr-level").value;
    var axisX = byId("fr-axis-x").value;
    var axisY = byId("fr-axis-y").value;

    var rawPts = studioState.frontierPoints || [];
    var pts = [];
    for (var i = 0; i < rawPts.length; i += 1) {
      if (levelFilter === "ALL" || rawPts[i].level === levelFilter) {
        pts.push(rawPts[i]);
      }
    }

    if (!snapshot || snapshot.state === "empty" || !pts.length) {
      fSvg.appendChild(svgEl(fSvg, "rect", { x: 10, y: 10, width: 520, height: 250, rx: 8, fill: "#0b1324", stroke: "#223457" }));
      fSvg.appendChild(svgEl(fSvg, "text", { x: 270, y: 138, fill: "#94a3b8", "text-anchor": "middle", "font-size": "12.5" },
        "当前证据桶内无 Pareto 前沿点 (空态绝不填充模拟实测点)"));
    } else {
      var minX = pts[0].metrics[axisX];
      var maxX = minX;
      var minY = pts[0].metrics[axisY];
      var maxY = minY;
      for (var p = 1; p < pts.length; p += 1) {
        var vx = pts[p].metrics[axisX];
        var vy = pts[p].metrics[axisY];
        if (vx < minX) { minX = vx; }
        if (vx > maxX) { maxX = vx; }
        if (vy < minY) { minY = vy; }
        if (vy > maxY) { maxY = vy; }
      }
      var spanX = maxX === minX ? Math.max(1, Math.abs(minX) || 1) : (maxX - minX);
      var spanY = maxY === minY ? Math.max(1e-3, Math.abs(minY) || 1) : (maxY - minY);

      var padLeft = 64;
      var padTop = 22;
      var w = 446;
      var h = 206;

      fSvg.appendChild(svgEl(fSvg, "rect", { x: padLeft, y: padTop, width: w, height: h, fill: "#0a1222", stroke: "#223457" }));
      fSvg.appendChild(svgEl(fSvg, "text", { x: padLeft + w / 2, y: 258, fill: "#93c5fd", "text-anchor": "middle", "font-size": "11" }, METRIC_LABELS[axisX]));
      fSvg.appendChild(svgEl(fSvg, "text", { x: 14, y: padTop + h / 2, fill: "#93c5fd", "font-size": "10.5", transform: "rotate(-90 14 " + (padTop + h / 2) + ")" }, METRIC_LABELS[axisY]));

      function px(val) { return padLeft + 16 + ((val - minX) / spanX) * (w - 32); }
      function py(val) { return padTop + h - 16 - ((val - minY) / spanY) * (h - 32); }

      /* 同等级点按 X 排序连接轨迹折线（严格区分 V1 与 V2/V3，不混合连线） */
      var byLvl = { V1: [], V2: [], V3: [] };
      for (var q = 0; q < pts.length; q += 1) {
        if (byLvl[pts[q].level]) {
          byLvl[pts[q].level].push(pts[q]);
        }
      }
      var lvlColors = { V1: "#38bdf8", V2: "#34d399", V3: "#fbbf24" };
      var lvls = ["V1", "V2", "V3"];
      for (var li = 0; li < lvls.length; li += 1) {
        var bucket = byLvl[lvls[li]];
        if (bucket.length > 1) {
          bucket.sort(function (a, b) { return a.metrics[axisX] - b.metrics[axisX]; });
          var poly = [];
          for (var bi = 0; bi < bucket.length; bi += 1) {
            poly.push(px(bucket[bi].metrics[axisX]).toFixed(1) + "," + py(bucket[bi].metrics[axisY]).toFixed(1));
          }
          fSvg.appendChild(svgEl(fSvg, "polyline", {
            points: poly.join(" "),
            fill: "none",
            stroke: lvlColors[lvls[li]],
            "stroke-width": "1.5",
            "stroke-dasharray": lvls[li] === "V1" ? "4,3" : "none"
          }));
        }
      }

      for (var idx = 0; idx < pts.length; idx += 1) {
        (function (pt) {
          var cx = px(pt.metrics[axisX]);
          var cy = py(pt.metrics[axisY]);
          var isCur = snapshot && pt.trial_id === snapshot.trial_id;
          var col = lvlColors[pt.level] || "#c084fc";
          if (isCur) {
            fSvg.appendChild(svgEl(fSvg, "circle", { cx: cx, cy: cy, r: 9, fill: "none", stroke: "#ffffff", "stroke-width": "2" }));
          }
          var dot = svgEl(fSvg, "circle", {
            cx: cx,
            cy: cy,
            r: isCur ? 5.5 : 4.5,
            fill: col,
            class: "svg-interactive",
            tabindex: "0"
          });
          dot.addEventListener("click", function () {
            loadSnapshot(snapshot.run_id, pt.trial_id);
          });
          dot.addEventListener("keydown", function (ev) {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              loadSnapshot(snapshot.run_id, pt.trial_id);
            }
          });
          fSvg.appendChild(dot);
          fSvg.appendChild(svgEl(fSvg, "text", {
            x: cx + 7, y: cy - 5, fill: "#cbd5e1", "font-size": "9.5"
          }, pt.trial_id + " (g" + pt.generation + ")"));
        })(pts[idx]);
      }

      var fTbl = el("table", { className: "data-table" });
      fTbl.appendChild(el("thead", null, [
        el("tr", null, [
          el("th", { text: "Trial / 代际" }),
          el("th", { text: "等级 / 行为格 cell" }),
          el("th", { text: "mfu / step_ns" }),
          el("th", { text: "HBM / 气泡 / 暴露通信" })
        ])
      ]));
      var fBody = el("tbody");
      for (var fi = 0; fi < pts.length; fi += 1) {
        (function (pt) {
          var tr = el("tr", {
            className: "row-clickable" + (snapshot && pt.trial_id === snapshot.trial_id ? " row-selected" : "")
          }, [
            el("td", { className: "mono", text: pt.trial_id + " · gen " + pt.generation }),
            el("td", { className: "mono", text: pt.level + " · [" + pt.cell.join(",") + "]" }),
            el("td", { className: "mono", text: fmtRatioPct(pt.metrics.mfu) + " / " + fmtNsToMs(pt.metrics.step_ns) }),
            el("td", { className: "mono", text: fmtBytesToGiB(pt.metrics.peak_hbm_bytes) + " / " + fmtRatioPct(pt.metrics.bubble_ratio) + " / " + fmtRatioPct(pt.metrics.comm_exposed_ratio) })
          ]);
          tr.addEventListener("click", function () {
            loadSnapshot(snapshot.run_id, pt.trial_id);
          });
          fBody.appendChild(tr);
        })(pts[fi]);
      }
      fTbl.appendChild(fBody);
      fWrap.appendChild(fTbl);
    }

    /* 五层信用账本聚合与 SVG */
    var credits = studioState.creditItems || [];
    var byLayer = {};
    for (var l = 0; l < CONTRACT_LAYERS.length; l += 1) {
      byLayer[CONTRACT_LAYERS[l]] = { reward: 0, trials: 0, wins: 0, rejects: 0 };
    }
    var maxReward = 0.0001;
    for (var ci = 0; ci < credits.length; ci += 1) {
      var cr = credits[ci];
      if (byLayer[cr.layer]) {
        byLayer[cr.layer].reward += cr.reward_sum;
        byLayer[cr.layer].trials += cr.trials;
        byLayer[cr.layer].wins += cr.wins;
        byLayer[cr.layer].rejects += cr.rejects;
        if (byLayer[cr.layer].reward > maxReward) {
          maxReward = byLayer[cr.layer].reward;
        }
      }
    }

    for (var rIdx = 0; rIdx < CONTRACT_LAYERS.length; rIdx += 1) {
      var lk = CONTRACT_LAYERS[rIdx];
      var st = byLayer[lk];
      var y = 14 + rIdx * 33;
      var barW = Math.max(2, (st.reward / maxReward) * 260);
      cSvg.appendChild(svgEl(cSvg, "text", { x: 8, y: y + 15, fill: LAYER_COLORS[lk], "font-size": "11", "font-weight": "700" }, LAYER_LABELS[lk]));
      cSvg.appendChild(svgEl(cSvg, "rect", { x: 136, y: y + 3, width: 264, height: 16, rx: 3, fill: "#0c1527" }));
      cSvg.appendChild(svgEl(cSvg, "rect", { x: 136, y: y + 3, width: barW, height: 16, rx: 3, fill: LAYER_COLORS[lk] }));
      cSvg.appendChild(svgEl(cSvg, "text", {
        x: 408, y: y + 15, fill: "#cbd5e1", "font-size": "10"
      }, "奖励=" + st.reward.toFixed(3) + " 胜/试=" + st.wins + "/" + st.trials));
    }

    if (credits.length) {
      var cTbl = el("table", { className: "data-table" });
      cTbl.appendChild(el("thead", null, [
        el("tr", null, [
          el("th", { text: "五层 (layer)" }),
          el("th", { text: "变异算子 (operator)" }),
          el("th", { text: "等级 / 归因方式" }),
          el("th", { text: "胜 / 试 / 拒" }),
          el("th", { text: "累计奖励" })
        ])
      ]));
      var cBody = el("tbody");
      for (var cj = 0; cj < credits.length; cj += 1) {
        var cItem = credits[cj];
        cBody.appendChild(el("tr", null, [
          el("td", { className: "mono", text: cItem.layer }),
          el("td", { className: "mono", text: cItem.operator }),
          el("td", { className: "mono", text: cItem.level + " · " + cItem.method }),
          el("td", { className: "mono", text: cItem.wins + " / " + cItem.trials + " / " + cItem.rejects }),
          el("td", { className: "mono", text: cItem.reward_sum.toFixed(4) })
        ]));
      }
      cTbl.appendChild(cBody);
      cWrap.appendChild(cTbl);
    }
  }

  /* ================= 视图四: 双框架受限补丁对比与脱敏导出 ================= */
  function buildPatchColumn(title, patches, snapshot) {
    var col = el("div", { className: "patch-card" });
    col.appendChild(el("h3", { className: "sub-title", text: title }));

    if (!patches.length) {
      col.appendChild(el("div", {
        className: "empty-notice",
        text: "当前选中 Trial 暂无该框架导出或迁移补丁记录。"
      }));
      return col;
    }

    for (var i = 0; i < patches.length; i += 1) {
      (function (p) {
        var block = el("div", { className: "card-block" });
        var stClass = p.status === "ready" ? "badge-ready" : (p.status === "partial" ? "badge-partial" : "badge-blocked");
        var head = el("div", { className: "sub-header" }, [
          el("div", null, [
            el("span", { className: "badge " + stClass, text: p.status }),
            el("span", { className: "mono", text: " " + p.patch_id + " @ " + p.revision })
          ]),
          el("button", { type: "button", className: "btn btn-chip", text: "下载脱敏 JSON" })
        ]);
        head.lastChild.addEventListener("click", function () {
          var q = snapshot && snapshot.snapshot_id ? { snapshot_id: snapshot.snapshot_id } : {};
          fetchApiJson("/patches/" + encodeURIComponent(p.patch_id), q).then(function (data) {
            var blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
            var url = URL.createObjectURL(blob);
            var a = el("a", { href: url, download: p.patch_id + ".json" });
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
          }).catch(function (err) {
            showAlert("下载补丁失败: " + err.message, true);
          });
        });
        block.appendChild(head);

        var flags = el("div", { className: "code-chip-list" }, [
          el("span", { className: "code-chip", text: p.restart ? "重启条件: 需重启训练进程组" : "重启条件: 无需重启" }),
          el("span", { className: "code-chip", text: "Tuner构件: " + (p.tuner_id ? shortHash(p.tuner_id) : "未绑定") })
        ]);
        block.appendChild(flags);

        if (p.unsupported && p.unsupported.length) {
          var unsup = el("div", { className: "code-chip-list top-gap" });
          for (var u = 0; u < p.unsupported.length; u += 1) {
            unsup.appendChild(el("span", { className: "code-chip chip-warn", text: "不可迁移: " + p.unsupported[u] }));
          }
          block.appendChild(unsup);
        }

        if (p.argv && p.argv.length) {
          block.appendChild(el("div", { className: "mono top-gap", text: "argv: " + p.argv.join(" ") }));
        }
        if (p.env && p.env.length) {
          var envParts = [];
          for (var e = 0; e < p.env.length; e += 1) {
            envParts.push(p.env[e].name + "=" + p.env[e].value);
          }
          block.appendChild(el("div", { className: "mono top-gap", text: "env: " + envParts.join(" ") }));
        }
        if (p.recipe && p.recipe.length) {
          var rTbl = el("table", { className: "data-table top-gap" });
          rTbl.appendChild(el("thead", null, [
            el("tr", null, [
              el("th", { text: "受限字面量字段 (field)" }),
              el("th", { text: "变更前 (before)" }),
              el("th", { text: "变更后 (after)" })
            ])
          ]));
          var rBody = el("tbody");
          for (var r = 0; r < p.recipe.length; r += 1) {
            rBody.appendChild(el("tr", null, [
              el("td", { className: "mono", text: p.recipe[r].field }),
              el("td", { className: "mono", text: JSON.stringify(p.recipe[r].before) }),
              el("td", { className: "mono", text: JSON.stringify(p.recipe[r].after) })
            ]));
          }
          rTbl.appendChild(rBody);
          block.appendChild(rTbl);
        }
        col.appendChild(block);
      })(patches[i]);
    }
    return col;
  }

  function renderPatches(snapshot) {
    var box = byId("patches-container");
    clearNode(box);
    byId("btn-pa-more").className = studioState.patchesCursor ? "btn btn-ghost" : "btn btn-ghost hidden";

    var patches = studioState.patchItems || [];
    var msList = [];
    var ttList = [];
    var otherList = [];
    for (var i = 0; i < patches.length; i += 1) {
      if (patches[i].framework === "mindspeed") {
        msList.push(patches[i]);
      } else if (patches[i].framework === "torchtitan_npu") {
        ttList.push(patches[i]);
      } else {
        otherList.push(patches[i]);
      }
    }
    box.appendChild(buildPatchColumn("MindSpeed 受限参数与补丁 (M 轨)", msList, snapshot));
    box.appendChild(buildPatchColumn("TorchTitan-NPU Python Recipe 差分 (T 轨)", ttList.concat(otherList), snapshot));
  }

  /* ================= 视图五: 智能体遥测与虚实记忆账本 ================= */
  function renderAgents(snapshot) {
    var agBox = byId("agents-container");
    var memKpis = byId("memory-kpis");
    var memSvg = byId("memory-svg");
    clearNode(agBox);
    clearNode(memKpis);
    clearNode(memSvg);

    byId("btn-ag-more").className = studioState.agentsCursor ? "btn btn-ghost" : "btn btn-ghost hidden";

    var agents = studioState.agentItems || [];
    if (!agents.length) {
      agBox.appendChild(el("div", {
        className: "empty-notice",
        text: "无智能体事件：当前快照未记录受管协同编排状态 (Astra / Carbon A-D)。"
      }));
    } else {
      var tbl = el("table", { className: "data-table" });
      tbl.appendChild(el("thead", null, [
        el("tr", null, [
          el("th", { text: "角色 (role)" }),
          el("th", { text: "模型 (model)" }),
          el("th", { text: "状态 (state)" }),
          el("th", { text: "任务 ID (task_id)" }),
          el("th", { text: "产物摘要 (artifact_id)" })
        ])
      ]));
      var tb = el("tbody");
      for (var i = 0; i < agents.length; i += 1) {
        var ag = agents[i];
        var cls = ag.state === "done" ? "badge-ready" :
          ag.state === "failed" ? "badge-reject" :
          ag.state === "running" ? "badge-stale" : "badge-neutral";
        tb.appendChild(el("tr", null, [
          el("td", { className: "mono", text: ag.role }),
          el("td", { className: "mono", text: ag.model }),
          el("td", null, [el("span", { className: "badge " + cls, text: ag.state })]),
          el("td", { className: "mono", text: ag.task_id }),
          el("td", { className: "mono", text: shortHash(ag.artifact_id) })
        ]));
      }
      tbl.appendChild(tb);
      agBox.appendChild(tbl);
    }

    var mem = snapshot && snapshot.memory ? snapshot.memory : {
      episodes: 0,
      lessons: 0,
      virtual_drafts: 0,
      maturity: { L0: 0, L1: 0, L2: 0, L3: 0, L4: 0 },
      calibration_id: null,
      holdout_mape: null
    };

    var cards = [
      { label: "累计演化轨迹 (episodes)", val: String(mem.episodes) },
      { label: "训练教训账本 (LL-TRAIN)", val: String(mem.lessons) },
      { label: "虚拟草案隔离池 (最高 L1)", val: String(mem.virtual_drafts) },
      {
        label: "Sim2Real 校准留出 MAPE",
        val: (mem.holdout_mape !== null && mem.holdout_mape !== undefined)
          ? fmtRatioPct(mem.holdout_mape) + " (" + shortHash(mem.calibration_id) + ")"
          : "未校准 (无真机配对)"
      }
    ];
    for (var c = 0; c < cards.length; c += 1) {
      memKpis.appendChild(el("div", { className: "kpi-card" }, [
        el("span", { className: "kpi-label", text: cards[c].label }),
        el("strong", { className: "kpi-value", text: cards[c].val })
      ]));
    }

    var mat = mem.maturity || {};
    var ladder = [
      { key: "L0", alt: "L0_EPISODE", label: "L0 单条观察", col: "#64748b" },
      { key: "L1", alt: "L1_PATTERN", label: "L1 模式/虚拟上限", col: "#38bdf8" },
      { key: "L2", alt: "L2_DRAFT", label: "L2 草案/源码种子", col: "#818cf8" },
      { key: "L3", alt: "L3_VALIDATED", label: "L3 实测验证", col: "#34d399" },
      { key: "L4", alt: "L4_STANDARD", label: "L4 跨域标准", col: "#fbbf24" }
    ];
    var maxCnt = 1;
    var counts = [];
    for (var m = 0; m < ladder.length; m += 1) {
      var cnt = mat[ladder[m].key] !== undefined ? mat[ladder[m].key] : (mat[ladder[m].alt] || 0);
      counts.push(cnt);
      if (cnt > maxCnt) {
        maxCnt = cnt;
      }
    }
    for (var b = 0; b < ladder.length; b += 1) {
      var bx = 30 + b * 92;
      var bh = Math.round((counts[b] / maxCnt) * 105);
      var by = 132 - bh;
      memSvg.appendChild(svgEl(memSvg, "rect", { x: bx, y: 27, width: 58, height: 105, rx: 4, fill: "#0c1527" }));
      if (bh > 0) {
        memSvg.appendChild(svgEl(memSvg, "rect", { x: bx, y: by, width: 58, height: bh, rx: 4, fill: ladder[b].col }));
      }
      memSvg.appendChild(svgEl(memSvg, "text", { x: bx + 29, y: Math.max(20, by - 5), fill: "#f8fafc", "text-anchor": "middle", "font-size": "11", "font-weight": "700" }, String(counts[b])));
      memSvg.appendChild(svgEl(memSvg, "text", { x: bx + 29, y: 152, fill: "#94a3b8", "text-anchor": "middle", "font-size": "9.5" }, ladder[b].label));
    }
  }

  /* ================= 双实验独立对照舱 (ms17 vs tt23) ================= */
  function renderCompareDrawer() {
    var grid = byId("compare-content");
    var svg = byId("compare-svg");
    clearNode(grid);
    clearNode(svg);

    var specs = [
      { id: "ms17", title: "实验 A · MindSpeed MoE (run_id = ms17)", col: "#38bdf8", snap: studioState.compareData.ms17 },
      { id: "tt23", title: "实验 B · TorchTitan-NPU GraphTrainer (run_id = tt23)", col: "#c084fc", snap: studioState.compareData.tt23 }
    ];

    for (var i = 0; i < specs.length; i += 1) {
      (function (sp) {
        var card = el("div", { className: "compare-card" });
        var hdr = el("div", { className: "sub-header" }, [
          el("h3", { className: "sub-title", text: sp.title }),
          el("button", { type: "button", className: "btn btn-chip", text: "切入主视图" })
        ]);
        hdr.lastChild.addEventListener("click", function () {
          loadSnapshot(sp.id, null);
        });
        card.appendChild(hdr);

        var sn = sp.snap;
        if (!sn || sn.missing) {
          card.appendChild(el("div", {
            className: "empty-notice",
            text: "尚未在存储中发现 " + sp.id + " 的已提交快照 (" + (sn && sn.error ? sn.error : "未运行") + ")。不生成任何虚拟占位指标。"
          }));
        } else {
          var f = sn.fsir;
          var r = sn.result;
          card.appendChild(el("div", {
            className: "mono",
            text: "框架=" + (f ? f.framework : "--") + " | profile=" + (f ? f.profile : "--") +
              " | 拓扑=" + (f ? f.topology_id : "--") + " (W=" + (f ? f.parallel.world_size : "--") + ")"
          }));
          card.appendChild(el("div", {
            className: "mono",
            text: "选中 Trial=" + sn.trial_id + " | 证据=" + (r ? (r.level + "/" + r.backend) : "--") +
              " | 裁决=" + (r ? r.verdict : "--") + " | 前沿点数=" + (sn.frontier ? sn.frontier.length : 0)
          }));
          if (r && r.metrics) {
            var tbl = el("table", { className: "data-table" });
            var tb = el("tbody");
            for (var mk = 0; mk < METRIC_KEYS.length; mk += 1) {
              var k = METRIC_KEYS[mk];
              tb.appendChild(el("tr", null, [
                el("td", { className: "mono", text: k }),
                el("td", { className: "mono", text: fmtMetricDisplay(k, r.metrics[k]) })
              ]));
            }
            tbl.appendChild(tb);
            card.appendChild(tbl);
          }
        }
        grid.appendChild(card);
      })(specs[i]);
    }

    /* 独立比率指标并列轮廓图（仅绘制无量纲比率 mfu / bubble_ratio / comm_exposed_ratio，耗时与显存按各自独立刻度标注） */
    var ratioKeys = ["mfu", "bubble_ratio", "comm_exposed_ratio"];
    svg.appendChild(svgEl(svg, "text", { x: 18, y: 20, fill: "#bae6fd", "font-size": "11.5", "font-weight": "700" },
      "无量纲比率指标独立对照 (两实验各自相对自身工作负载与拓扑定义):"));
    for (var rk = 0; rk < ratioKeys.length; rk += 1) {
      var key = ratioKeys[rk];
      var baseY = 40 + rk * 48;
      svg.appendChild(svgEl(svg, "text", { x: 18, y: baseY + 18, fill: "#cbd5e1", "font-size": "11" }, METRIC_LABELS[key]));
      for (var si = 0; si < specs.length; si += 1) {
        var sObj = specs[si].snap;
        var val = (sObj && !sObj.missing && sObj.result && sObj.result.metrics) ? sObj.result.metrics[key] : null;
        var ry = baseY + si * 18;
        svg.appendChild(svgEl(svg, "rect", { x: 240, y: ry, width: 520, height: 13, rx: 3, fill: "#0c1527" }));
        if (val !== null) {
          svg.appendChild(svgEl(svg, "rect", { x: 240, y: ry, width: Math.max(2, val * 520), height: 13, rx: 3, fill: specs[si].col }));
        }
        svg.appendChild(svgEl(svg, "text", { x: 770, y: ry + 11, fill: specs[si].col, "font-size": "10.5" },
          specs[si].id + ": " + (val !== null ? fmtRatioPct(val) : "未提交")));
      }
    }
  }

  function loadCompareExperiments() {
    var drawer = byId("compare-drawer");
    drawer.classList.remove("hidden");

    function grab(runName) {
      return fetchApiJson("", { run_id: runName }).catch(function (err) {
        return { missing: true, error: err.message || ("HTTP " + err.status) };
      });
    }

    return Promise.all([grab("ms17"), grab("tt23")]).then(function (pairRes) {
      studioState.compareData.ms17 = pairRes[0];
      studioState.compareData.tt23 = pairRes[1];
      renderCompareDrawer();
    });
  }

  /* ================= 主入口 loadSnapshot 与分页控制 ================= */
  function renderTrainingHistory(snap) {
    var svg = byId("history-svg");
    clearNode(svg);
    if (!snap.snapshot_id) { return; }
    var rows = [];
    function read(cursor) {
      return fetchApiJson("/trials", {snapshot_id: snap.snapshot_id, cursor: cursor, limit: 500})
        .then(function (page) {
          if (studioState.snapshot !== snap) { return; }
          rows = rows.concat(page.items);
          if (page.next_cursor) { return read(page.next_cursor); }
          var trial = byId("select-trial-id");
          var overlay = byId("tl-overlay-trial");
          var byGeneration = new Map();
          var baseline = null;
          rows.forEach(function (row) {
            var label = row.trial_id + "  ·  G" + row.generation + "  ·  " + row.operator +
              "  ·  " + (row.issue || row.verdict);
            if (!Array.from(trial.options).some(function (o) {return o.value === row.trial_id;})) {
              trial.appendChild(el("option", {value: row.trial_id, text: label}));
            }
            if (!row.metrics || row.level !== "V1") { return; }
            if (row.baseline_id === null) {baseline = row.metrics.step_ns;}
            if (row.trial_id !== snap.trial_id && !Array.from(overlay.options).some(function (o) {
              return o.value === row.trial_id;
            })) { overlay.appendChild(el("option", {value: row.trial_id, text: label})); }
            var current = byGeneration.get(row.generation);
            if (!current || row.metrics.step_ns < current.metrics.step_ns) {byGeneration.set(row.generation, row);}
          });
          if (!baseline || !byGeneration.size) {return;}
          var best = null;
          var series = Array.from(byGeneration.keys()).sort(function(a,b){return a-b;}).map(function (g) {
            var next = byGeneration.get(g);
            if (!best || next.metrics.step_ns < best.metrics.step_ns) {best = next;}
            return {g: g, best: best, gain: baseline / best.metrics.step_ns};
          });
          var high = Math.max(1.001,series[series.length-1].gain);
          var points = series.map(function (v,i) {
            v.x = 52 + 748*i/Math.max(1,series.length-1);
            v.y = 116 - 84*(v.gain-1)/(high-1);
            return v.x+","+v.y;
          });
          svg.appendChild(svgEl(svg,"line",{x1:32,x2:830,y1:116,y2:116,stroke:"#324765"}));
          svg.appendChild(svgEl(svg,"polyline",{points:points.join(" "),fill:"none",stroke:"#38bdf8","stroke-width":3}));
          series.forEach(function(v,i){
            var point=svgEl(svg,"circle",{cx:v.x,cy:v.y,r:6,fill:"#34d399",role:"button",
              class:"svg-interactive",tabindex:0,"aria-label":v.best.trial_id});
            function select(){ loadSnapshot(snap.run_id,v.best.trial_id); }
            point.addEventListener("click",select);
            point.addEventListener("keydown",function(ev){if(ev.key==="Enter"){select();}});
            svg.appendChild(point);
            if (i % Math.ceil(series.length/12) === 0) {
              svg.appendChild(svgEl(svg,"text",{x:v.x,y:144,fill:"#94a3b8","text-anchor":"middle","font-size":12},"G"+v.g));
              svg.appendChild(svgEl(svg,"text",{x:v.x,y:v.y-14,fill:"#bae6fd","text-anchor":"middle","font-size":13},
                v.gain.toFixed(4)+"×"));
            }
          });
        });
    }
    read(null).catch(function(){showAlert("无法读取当前快照的候选记录",true);});
  }

  function loadSnapshot(runId, trialId) {
    showAlert("", false);
    var params = {};
    if (runId) {
      params.run_id = runId;
    }
    if (trialId) {
      params.trial_id = trialId;
    }

    return fetchApiJson("", params).then(function (snap) {
      studioState.snapshot = snap;
      studioState.selectedGraphItem = null;
      studioState.overlayTrialId = "";
      studioState.overlayEventsByNode = {};
      studioState.timelineEvents = (snap.timeline || []).slice();
      studioState.timelineCursor = null;
      studioState.frontierPoints = (snap.frontier || []).slice();
      studioState.frontierCursor = null;
      studioState.creditItems = (snap.credits || []).slice();
      studioState.creditsCursor = null;
      studioState.patchItems = (snap.patches || []).slice();
      studioState.patchesCursor = null;
      studioState.agentItems = (snap.agents || []).slice();
      studioState.agentsCursor = null;

      if (snap.run_id) {
        byId("input-run-id").value = snap.run_id;
      }
      if (snap.state === "stale") {
        showAlert("注意：最新代次存在不完整或损坏对象，已自动安全回退至上一完整快照 (state = stale)。", false);
      }

      updateHeaderAndKpis(snap);
      renderVirtualProfile(snap.v15_virtual_runtime);
      renderTrainingHistory(snap);
      studioState.timelineFilters = {trial_id:snap.trial_id};
      syncTimelineFilterOptions(studioState.timelineEvents, snap.topology);
      renderGraph(snap);
      renderTimeline(snap);
      renderFrontier(snap);
      renderPatches(snap);
      renderAgents(snap);

      /* 若快照非空，按 snapshot_id 探测分页游标以支持超过 100 条首屏上限的数据流 */
      if (snap.snapshot_id) {
        probeSubresourceCursors(snap);
      }
      return snap;
    }).catch(function (err) {
      showAlert("加载快照失败 (" + err.message + ")。请确认 run_id / trial_id 合法且快照已提交。", true);
      return null;
    });
  }

  function probeSubresourceCursors(snap) {
    var sid = snap.snapshot_id;
    var tid = snap.trial_id;
    if ((snap.timeline || []).length >= 100) {
      fetchApiJson("/timeline", { snapshot_id: sid, trial_id: tid, limit: 100 }).then(function (pg) {
        if (studioState.snapshot && studioState.snapshot.snapshot_id === sid) {
          studioState.timelineEvents = pg.items || [];
          studioState.timelineCursor = pg.next_cursor;
          syncTimelineFilterOptions(studioState.timelineEvents, snap.topology);
          renderTimeline(studioState.snapshot);
        }
      }).catch(function () {});
    }
    if ((snap.frontier || []).length >= 100) {
      fetchApiJson("/frontier", { snapshot_id: sid, limit: 100 }).then(function (pg) {
        if (studioState.snapshot && studioState.snapshot.snapshot_id === sid) {
          studioState.frontierPoints = pg.items || [];
          studioState.frontierCursor = pg.next_cursor;
          renderFrontier(studioState.snapshot);
        }
      }).catch(function () {});
    }
  }

  function loadMorePage(resource, stateListKey, stateCursorKey, extraParams, rerenderFn) {
    var snap = studioState.snapshot;
    var cur = studioState[stateCursorKey];
    if (!snap || !snap.snapshot_id || !cur) {
      return;
    }
    var q = { snapshot_id: snap.snapshot_id, cursor: cur, limit: 200 };
    var eks = Object.keys(extraParams || {});
    for (var i = 0; i < eks.length; i += 1) {
      q[eks[i]] = extraParams[eks[i]];
    }
    fetchApiJson("/" + resource, q).then(function (pg) {
      if (!studioState.snapshot || studioState.snapshot.snapshot_id !== snap.snapshot_id) {
        return;
      }
      studioState[stateListKey] = studioState[stateListKey].concat(pg.items || []);
      studioState[stateCursorKey] = pg.next_cursor;
      rerenderFn(studioState.snapshot);
    }).catch(function (err) {
      showAlert("分页读取冲突或失败 (" + err.message + ")，请重新加载最新快照。", true);
    });
  }

  function applyServerTimelineQuery() {
    var snap = studioState.snapshot;
    if (!snap || !snap.snapshot_id) {
      return;
    }
    var q = { snapshot_id: snap.snapshot_id, trial_id: snap.trial_id, limit: 300 };
    var rk = byId("tl-rank").value;
    var st = byId("tl-start").value;
    var en = byId("tl-end").value;
    var sm = byId("tl-stream").value;
    var gp = byId("tl-group").value;
    var nl = byId("tl-netlayer").value;
    if (rk !== "") { q.rank = rk; }
    if (st !== "") { q.start_ns = st; }
    if (en !== "") { q.end_ns = en; }
    if (sm !== "") { q.stream = sm; }
    if (gp !== "") { q.group_id = gp; }
    if (nl !== "") { q.netlayer = nl; }

    studioState.timelineFilters = Object.assign({},q);
    delete studioState.timelineFilters.limit;
    fetchApiJson("/timeline", q).then(function (pg) {
      if (studioState.snapshot !== snap) { return; }
      studioState.timelineEvents = pg.items || [];
      studioState.timelineCursor = pg.next_cursor;
      renderTimeline(studioState.snapshot);
    }).catch(function (err) {
      showAlert("时间线区间查询失败: " + err.message, true);
    });
  }

  function loadOverlayTrialTimeline(targetTrialId) {
    var snap = studioState.snapshot;
    studioState.overlayTrialId = targetTrialId;
    studioState.overlayEventsByNode = {};
    if (!snap || !snap.snapshot_id || !targetTrialId) {
      renderTimeline(snap);
      return;
    }
    fetchApiJson("/timeline", { snapshot_id: snap.snapshot_id, trial_id: targetTrialId, limit: 500 })
      .then(function (pg) {
        var list = pg.items || [];
        var map = {};
        for (var i = 0; i < list.length; i += 1) {
          map[list[i].node_id + "::" + list[i].rank] = list[i];
          map[list[i].event_id] = list[i];
        }
        studioState.overlayEventsByNode = map;
        renderTimeline(studioState.snapshot);
      })
      .catch(function (err) {
        showAlert("加载叠放参照 Trial 失败: " + err.message, true);
      });
  }

  function bindUiEvents() {
    byId("btn-load-run").addEventListener("click", function () {
      var rid = byId("input-run-id").value.trim();
      var tid = byId("select-trial-id").value;
      loadSnapshot(rid || null, studioState.snapshot && rid === studioState.snapshot.run_id ? tid || null : null);
    });

    byId("select-trial-id").addEventListener("change", function () {
      var rid = (studioState.snapshot && studioState.snapshot.run_id) || byId("input-run-id").value.trim();
      var tid = byId("select-trial-id").value;
      loadSnapshot(rid || null, tid || null);
    });

    byId("btn-preset-ms17").addEventListener("click", function () {
      byId("input-run-id").value = "ms17";
      loadSnapshot("ms17", null);
    });

    byId("btn-preset-tt23").addEventListener("click", function () {
      byId("input-run-id").value = "tt23";
      loadSnapshot("tt23", null);
    });

    byId("btn-compare-runs").addEventListener("click", loadCompareExperiments);
    byId("btn-refresh-compare").addEventListener("click", loadCompareExperiments);
    byId("btn-close-compare").addEventListener("click", function () {
      byId("compare-drawer").classList.add("hidden");
    });

    /* 视图页签切换 */
    var tabs = document.querySelectorAll(".tab-btn");
    var viewIds = ["view-graph", "view-timeline", "view-frontier", "view-patches", "view-agents"];
    for (var i = 0; i < tabs.length; i += 1) {
      (function (btn) {
        btn.addEventListener("click", function () {
          var target = btn.getAttribute("data-view-target");
          for (var j = 0; j < tabs.length; j += 1) {
            tabs[j].classList.toggle("active", tabs[j] === btn);
          }
          for (var k = 0; k < viewIds.length; k += 1) {
            var sec = byId(viewIds[k]);
            if (target === "all" || viewIds[k] === target) {
              sec.classList.remove("hidden");
            } else {
              sec.classList.add("hidden");
            }
          }
        });
      })(tabs[i]);
    }

    byId("tl-mode").addEventListener("change", function () { renderTimeline(studioState.snapshot); });
    byId("tl-netlayer").addEventListener("change", function () { renderTimeline(studioState.snapshot); });
    byId("tl-rank").addEventListener("change", function () { renderTimeline(studioState.snapshot); });
    byId("tl-stream").addEventListener("change", function () { renderTimeline(studioState.snapshot); });
    byId("tl-group").addEventListener("change", function () { renderTimeline(studioState.snapshot); });
    byId("btn-tl-apply").addEventListener("click", applyServerTimelineQuery);
    byId("tl-overlay-trial").addEventListener("change", function () {
      loadOverlayTrialTimeline(byId("tl-overlay-trial").value);
    });

    byId("btn-tl-more").addEventListener("click", function () {
      var snap = studioState.snapshot;
      loadMorePage("timeline", "timelineEvents", "timelineCursor",
        studioState.timelineFilters || {}, renderTimeline);
    });
    byId("btn-fr-more").addEventListener("click", function () {
      loadMorePage("frontier", "frontierPoints", "frontierCursor", {}, renderFrontier);
    });
    byId("btn-cr-more").addEventListener("click", function () {
      loadMorePage("credits", "creditItems", "creditsCursor", {}, renderFrontier);
    });
    byId("btn-pa-more").addEventListener("click", function () {
      var snap = studioState.snapshot;
      loadMorePage("patches", "patchItems", "patchesCursor",
        snap ? { trial_id: snap.trial_id } : {}, renderPatches);
    });
    byId("btn-ag-more").addEventListener("click", function () {
      loadMorePage("agents", "agentItems", "agentsCursor", {}, renderAgents);
    });

    byId("fr-level").addEventListener("change", function () { renderFrontier(studioState.snapshot); });
    byId("fr-axis-x").addEventListener("change", function () { renderFrontier(studioState.snapshot); });
    byId("fr-axis-y").addEventListener("change", function () { renderFrontier(studioState.snapshot); });
  }

  /* 暴露规范要求的六个核心渲染与加载入口 */
  window.loadSnapshot = loadSnapshot;
  window.renderGraph = renderGraph;
  window.renderTimeline = renderTimeline;
  window.renderFrontier = renderFrontier;
  window.renderPatches = renderPatches;
  window.renderAgents = renderAgents;

  document.addEventListener("DOMContentLoaded", function () {
    bindUiEvents();
    var initSearch = new URLSearchParams(window.location.search || "");
    var initRun = initSearch.get("run_id");
    var initTrial = initSearch.get("trial_id");
    loadSnapshot(initRun || null, initTrial || null);
  });
})();
