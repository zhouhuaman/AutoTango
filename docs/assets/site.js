/* ==========================================================================
   AutoTango v5.2 · Full-Stack Ascend RSI Documentation Portal Runtime
   Zero-build interactive SPA with Marked / Mermaid / KaTeX / Highlight.js
   + Built-in Offline Fallback Renderer, Scroll-Spy TOC, Cmd+K Search & SVG Zoom
   ========================================================================== */
(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. Canonical 44-Chapter (+ Home) Curriculum Navigation Tree
        MUST match mkdocs.yml, docs/assets/build_index.py, and docs/index.md
     ------------------------------------------------------------------------ */
  const NAV_TREE = [
    {
      "partId": "home",
      "partTitle": "首页",
      "chapters": [
        {
          "code": "HOME",
          "path": "index.md",
          "title": "昇腾全栈性能优化手册"
        }
      ],
      "isHome": true
    },
    {
      "partId": "part-0",
      "partTitle": "Part 0 · 硬件与三大场景总览",
      "chapters": [
        {
          "code": "0.1",
          "path": "00-foundations/01-ascend-hardware-architecture.md",
          "title": "达芬奇微架构与 Roofline"
        },
        {
          "code": "0.2",
          "path": "00-foundations/02-llm-infra-landscape.md",
          "title": "预训练 · 推理 · RL 三大场景全景"
        },
        {
          "code": "0.3",
          "path": "00-foundations/03-ecosystem-docs-index.md",
          "title": "八大昇腾上游框架文档总索引"
        }
      ]
    },
    {
      "partId": "part-1",
      "partTitle": "Part 1 · 大模型预训练",
      "chapters": [
        {
          "code": "1.1",
          "path": "01-pretraining/01-fundamentals-and-memory.md",
          "title": "单层计算、显存峰值与词表投影"
        },
        {
          "code": "1.2",
          "path": "01-pretraining/02-recompute-offload-and-precision.md",
          "title": "重算、卸载、优化器与低精度"
        },
        {
          "code": "1.3",
          "path": "01-pretraining/03-packed-sequence-and-isolation.md",
          "title": "长序列变长拼包与跨段零泄漏"
        },
        {
          "code": "1.4",
          "path": "01-pretraining/04-dp-fsdp2-and-tp-mc2.md",
          "title": "数据并行、FSDP2、TP 与 MC2"
        },
        {
          "code": "1.5",
          "path": "01-pretraining/05-context-and-pipeline-parallel.md",
          "title": "上下文并行与流水线调度"
        },
        {
          "code": "1.6",
          "path": "01-pretraining/06-moe-ep-and-hccl.md",
          "title": "MoE 专家并行与 HCCL 通信"
        },
        {
          "code": "1.7",
          "path": "01-pretraining/07-mindspeed-llm-deep-dive.md",
          "title": "MindSpeed-LLM 深度剖析"
        },
        {
          "code": "1.8",
          "path": "01-pretraining/08-torchtitan-npu-deep-dive.md",
          "title": "TorchTitan-NPU 深度剖析"
        },
        {
          "code": "1.9",
          "path": "01-pretraining/09-pretraining-pitfalls-and-docs.md",
          "title": "910B2 八大陷阱与官方文档总表"
        }
      ]
    },
    {
      "partId": "part-2",
      "partTitle": "Part 2 · 大模型推理 Serving",
      "chapters": [
        {
          "code": "2.1",
          "path": "02-serving/01-prefill-decode-and-kv-cache.md",
          "title": "Prefill/Decode 物理与整页 KV 池"
        },
        {
          "code": "2.2",
          "path": "02-serving/02-kv-offload-pd-and-slo.md",
          "title": "KV 多级卸载、PD 分离与 SLO 调度"
        },
        {
          "code": "2.3",
          "path": "02-serving/03-graph-capture-and-async-sched.md",
          "title": "图捕获、静态编译与异步重叠"
        },
        {
          "code": "2.4",
          "path": "02-serving/04-radix-speculative-and-quant.md",
          "title": "Radix 前缀复用、投机解码与量化"
        },
        {
          "code": "2.5",
          "path": "02-serving/05-vllm-ascend-and-sglang-arch.md",
          "title": "vLLM-Ascend 与 SGLang 架构对照"
        },
        {
          "code": "2.6",
          "path": "02-serving/06-single-and-dual-card-dense.md",
          "title": "单卡 8B 与双卡 14B Dense 实战"
        },
        {
          "code": "2.7",
          "path": "02-serving/07-moe-ep-and-eplb-serving.md",
          "title": "大规模 MoE 专家并行与 EPLB"
        },
        {
          "code": "2.8",
          "path": "02-serving/08-hybrid-lfm25-and-serving-docs.md",
          "title": "LFM2.5 混合推理与官方文档总表"
        }
      ]
    },
    {
      "partId": "part-3",
      "partTitle": "Part 3 · 在线强化学习 (RL)",
      "chapters": [
        {
          "code": "3.1",
          "path": "03-rl/01-grpo-ppo-math-and-lifecycle.md",
          "title": "PPO/GRPO 数学、GAE/KL 与显存潮汐"
        },
        {
          "code": "3.2",
          "path": "03-rl/02-online-rl-algorithms-evolution.md",
          "title": "在线 RL 算法演进：DAPO、IS 与 LoRA"
        },
        {
          "code": "3.3",
          "path": "03-rl/03-weight-resharding-and-graph-stability.md",
          "title": "控制器、权重重切分与图地址稳定"
        },
        {
          "code": "3.4",
          "path": "03-rl/04-placement-offload-and-multi-turn.md",
          "title": "角色摆位、卸载、续跑与多轮沙箱"
        },
        {
          "code": "3.5",
          "path": "03-rl/05-verl-ascend-deep-dive.md",
          "title": "verl-Ascend 深度剖析"
        },
        {
          "code": "3.6",
          "path": "03-rl/06-mindspeed-rl-deep-dive.md",
          "title": "MindSpeed-RL 深度剖析"
        },
        {
          "code": "3.7",
          "path": "03-rl/07-hybrid-lfm25-rl-and-docs.md",
          "title": "LFM2.5 混合架构 RL 与官方文档总表"
        }
      ]
    },
    {
      "partId": "part-4",
      "partTitle": "Part 4 · AutoTango 全栈 RSI",
      "chapters": [
        {
          "code": "4.1",
          "path": "04-rsi-architecture/01-overview-and-fullstack-ir.md",
          "title": "总体架构与全栈统一 IR"
        },
        {
          "code": "4.2",
          "path": "04-rsi-architecture/02-knowledge-base-and-guards.md",
          "title": "全栈知识库、Atom 与 7-Slot 护栏"
        },
        {
          "code": "4.3",
          "path": "04-rsi-architecture/03-tango-hgr-retrieval.md",
          "title": "Tango-HGR 四通道检索与治理"
        },
        {
          "code": "4.4",
          "path": "04-rsi-architecture/04-evolution-and-memory.md",
          "title": "帕累托进化、MAP-Elites 与三层记忆"
        },
        {
          "code": "4.5",
          "path": "04-rsi-architecture/05-virtual-runtime-and-sim2real.md",
          "title": "V1/V1.5 虚拟拦截与 Sim2Real 校准"
        },
        {
          "code": "4.6",
          "path": "04-rsi-architecture/06-v60-meta-compiler-and-learned-infra.md",
          "title": "v6.0 蓝图：元编译器与可学习 AI Infra"
        }
      ]
    },
    {
      "partId": "part-5",
      "partTitle": "Part 5 · 使用与开发手册",
      "chapters": [
        {
          "code": "5.1",
          "path": "05-guides/01-quickstart-and-cli.md",
          "title": "快速上手、离线 CLI 与 Studio"
        },
        {
          "code": "5.2",
          "path": "05-guides/02-extending-autotango.md",
          "title": "开发者扩展：原子、LUT 与适配器"
        },
        {
          "code": "5.3",
          "path": "05-guides/03-troubleshooting-and-multi-agent.md",
          "title": "13 项排错速查与多 Agent 协同"
        }
      ]
    },
    {
      "partId": "part-6",
      "partTitle": "Part 6 · 实证基准与 24 题战报",
      "chapters": [
        {
          "code": "6.1",
          "path": "06-benchmarks/01-operator-rsi-and-910b2-calibration.md",
          "title": "算子 RSI 与 910B2 V2 校准"
        },
        {
          "code": "6.2",
          "path": "06-benchmarks/02-pretraining-t01-t06.md",
          "title": "预训练 T01–T06 真机实测"
        },
        {
          "code": "6.3",
          "path": "06-benchmarks/03-rl-r01-r05.md",
          "title": "强化学习 R01–R05 真机实测"
        },
        {
          "code": "6.4",
          "path": "06-benchmarks/04-serving-s01-s13.md",
          "title": "推理服务 S01–S13 真机实测"
        },
        {
          "code": "6.5",
          "path": "06-benchmarks/05-master-24task-report.md",
          "title": "AscendInfraBench 24 题全栈总战报"
        }
      ]
    },
    {
      "partId": "part-7",
      "partTitle": "Part 7 · openPangu 昇腾超节点全栈实践",
      "chapters": [
        {
          "code": "7.1",
          "path": "07-openpangu/01-openpangu-training-system.md",
          "title": "505B 预训练与 950 超节点低精训练"
        },
        {
          "code": "7.2",
          "path": "07-openpangu/02-openpangu-rl-and-sandbox.md",
          "title": "Agentic RL 与十万级异构沙箱平台"
        },
        {
          "code": "7.3",
          "path": "07-openpangu/03-openpangu-inference-system.md",
          "title": "A3 超节点推理与 GenRec-Infer"
        },
        {
          "code": "7.4",
          "path": "07-openpangu/04-openpangu-ascend-ops.md",
          "title": "openPangu-op 核心算子重写与 KIR 映射"
        }
      ]
    }
  ];

  // Flatten chapters in canonical reading order
  const FLAT_CHAPTERS = [];
  const CHAPTER_BY_PATH = new Map();
  NAV_TREE.forEach((group) => {
    group.chapters.forEach((ch) => {
      const entry = {
        ...ch,
        partId: group.partId,
        partTitle: group.partTitle,
        isHome: Boolean(group.isHome),
        index: FLAT_CHAPTERS.length
      };
      FLAT_CHAPTERS.push(entry);
      CHAPTER_BY_PATH.set(ch.path, entry);
    });
  });

  // Expose canonical manifest for automated inspection
  window.AUTOTANGO_NAV_TREE = NAV_TREE;

  /* ------------------------------------------------------------------------
     2. Application State & Storage Keys
     ------------------------------------------------------------------------ */
  const THEME_KEY = "autotango_docs_theme";
  const COLLAPSED_KEY = "autotango_docs_collapsed_parts";

  const state = {
    currentPath: "index.md",
    collapsedParts: new Set(),
    expandedChapters: new Set(),
    chapterHeadings: new Map(),
    docCache: new Map(),
    searchIndex: null,
    searchResults: [],
    selectedSearchIdx: 0,
    scrollSpyObserver: null,
    routeId: 0
  };

  /* ------------------------------------------------------------------------
     3. Utility Helpers (HTML Escaping, Slugification, Path Resolution)
     ------------------------------------------------------------------------ */

  const siteRoot = new URL("../", document.currentScript.src);
  const icons = {
    home: "M3 10 12 3l9 7v11h-6v-7H9v7H3Z",
    info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v6m0-10v.5",
    tip: "M9 17c0-3-4-3-4-8a7 7 0 1 1 14 0c0 5-4 5-4 8ZM10 21h4",
    pin: "M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17l-6-4Z",
    warning: "M12 3 2 21h20ZM12 9v5m0 3v.3",
    stop: "M8 2h8l6 6v8l-6 6H8l-6-6V8ZM12 7v6m0 4v.2",
    clock: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 6v6l4 2",
    chip: "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
    layers: "m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
    server: "M3 4h18v6H3ZM3 14h18v6H3ZM7 7h.5M7 17h.5",
    cycle: "M20 11a8 8 0 0 0-14-5L3 9m0-6v6h6M4 13a8 8 0 0 0 14 5l3-3m0 6v-6h-6",
    copy: "M8 8h13v13H8ZM15 5V3H3v12h2",
    code: "m7 7-5 5 5 5m10-10 5 5-5 5m-3-13-4 16",
    check: "m4 12 5 5L20 6",
    expand: "M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
    close: "M6 6l12 12M18 6 6 18",
    plus: "M5 12h14M12 5v14",
    minus: "M5 12h14",
    prev: "M20 12H4l7-7m-7 7 7 7",
    next: "M4 12h16l-7-7m7 7-7 7"
  };

  function icon(name) {
    return `<svg class="at-icon" width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function slugify(text, slugCounts) {
    const clean = String(text || "")
      .replace(/<[^>]+>/g, "")
      .replace(/[`*_~]/g, "")
      .trim()
      .toLowerCase()
      .replace(/[^\w\u4e00-\u9fff\s-]/g, "")
      .replace(/\s+/g, "-")
      .replace(/-+/g, "-")
      .replace(/^-|-$/g, "") || "section";
    if (!slugCounts) return clean;
    const count = slugCounts.get(clean) || 0;
    slugCounts.set(clean, count + 1);
    return count === 0 ? clean : `${clean}-${count}`;
  }

  function normalizeDocPath(rawPath) {
    let p = String(rawPath || "").trim();
    p = p.replace(/^#\/?/, "").replace(/^\.\//, "").replace(/^\/+/, "");
    if (!p || p === "/") return "index.md";
    if (p === "README.md") return "index.md";
    if (!p.endsWith(".md") && CHAPTER_BY_PATH.has(`${p}.md`)) {
      return `${p}.md`;
    }
    return p;
  }

  function resolveRelativePath(baseDocPath, hrefPath) {
    if (hrefPath.startsWith("/")) {
      return normalizeDocPath(hrefPath.slice(1));
    }
    const baseParts = baseDocPath.split("/");
    baseParts.pop(); // directory of current doc
    const relParts = hrefPath.split("/");
    for (const seg of relParts) {
      if (!seg || seg === ".") continue;
      if (seg === "..") {
        baseParts.pop();
      } else {
        baseParts.push(seg);
      }
    }
    return normalizeDocPath(baseParts.join("/"));
  }

  function computeReadingStats(markdown) {
    const plain = String(markdown || "")
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/`[^`\n]+`/g, " ")
      .replace(/[#>*_\-\[\]()!|]/g, " ");
    const cjkChars = (plain.match(/[\u4e00-\u9fff]/g) || []).length;
    const enWords = (plain.replace(/[\u4e00-\u9fff]/g, " ").match(/[A-Za-z0-9_.-]+/g) || []).length;
    const effectiveWords = cjkChars + enWords;
    const minutes = Math.max(1, Math.round(cjkChars / 380 + enWords / 220));
    return { cjkChars, enWords, effectiveWords, minutes };
  }

  /* ------------------------------------------------------------------------
     4. Theme Management (Light / Dark + Mermaid Sync)
     ------------------------------------------------------------------------ */
  function getInitialTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
    return "light";
  }

  function applyTheme(theme, rerenderDiagrams) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_) {}
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) {
      btn.setAttribute("aria-label", theme === "dark" ? "切换至浅色模式" : "切换至深色模式");
      btn.innerHTML = theme === "dark"
        ? '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><circle cx="12" cy="12" r="5"></circle><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"></path></svg>'
        : '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>';
    }
    if (rerenderDiagrams) {
      renderMermaidDiagrams();
    }
  }

  /* ------------------------------------------------------------------------
     5. Offline-Resilient Markdown + Math + Callout + Code Pipeline
     ------------------------------------------------------------------------ */
  const CALLOUT_META = {
    NOTE: { cls: "callout-note", label: "说明", icon: icon("info") },
    TIP: { cls: "callout-tip", label: "建议", icon: icon("tip") },
    IMPORTANT: { cls: "callout-important", label: "要点", icon: icon("pin") },
    WARNING: { cls: "callout-warning", label: "注意", icon: icon("warning") },
    CAUTION: { cls: "callout-caution", label: "风险", icon: icon("stop") },
    DANGER: { cls: "callout-caution", label: "危险", icon: icon("stop") }
  };

  function offlineHighlightCode(rawCode, lang) {
    let html = escapeHtml(rawCode);
    const l = String(lang || "").toLowerCase();
    if (!l || l === "text" || l === "plaintext" || l === "ascii") return html;
    // Lightweight zero-CDN token highlighter for Python / C++ / Bash / JSON / YAML
    const token = /(#[^\n]*|\/\/[^\n]*)|(\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|with|try|except|raise|True|False|None|async|await|constexpr|static|inline|template|typename|void|int|float|double|bool|auto|const|struct)\b)|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b/g;
    html = html.replace(token, (value, comment, keyword) =>
      `<span class="tok-${comment ? "com" : keyword ? "kw" : "num"}">${value}</span>`);
    return html;
  }

  function renderCodeCard(code, lang) {
    const cleanLang = String(lang || "").trim();
    if (cleanLang.toLowerCase() === "mermaid") {
      const encoded = encodeURIComponent(code);
      return (
        `<div class="mermaid-card">` +
        `<div class="mermaid-toolbar">` +
        `<span>Mermaid</span>` +
        `<button type="button" class="mermaid-zoom-btn" data-zoom-mermaid="1" disabled>${icon("expand")} 放大查看</button>` +
        `</div>` +
        `<div class="mermaid-stage" data-mermaid-src="${encoded}">` +
        `<pre class="mermaid-fallback-pre">${escapeHtml(code)}</pre>` +
        `</div>` +
        `</div>`
      );
    }

    let highlighted = "";
    if (window.hljs) {
      try {
        if (cleanLang && window.hljs.getLanguage(cleanLang)) {
          highlighted = window.hljs.highlight(code, { language: cleanLang }).value;
        } else {
          highlighted = window.hljs.highlightAuto(code).value;
        }
      } catch (_) {
        highlighted = offlineHighlightCode(code, cleanLang);
      }
    } else {
      highlighted = offlineHighlightCode(code, cleanLang);
    }

    const label = cleanLang || "code";
    const encodedRaw = encodeURIComponent(code);
    return (
      `<div class="code-block-wrapper">` +
      `<div class="code-block-header">` +
      `<span class="code-lang-label">${icon("code")}${escapeHtml(label)}</span>` +
      `<button type="button" class="copy-code-btn" data-raw-code="${encodedRaw}" aria-live="polite">${icon("copy")}复制</button>` +
      `</div>` +
      `<pre><code class="hljs language-${escapeHtml(label)}">${highlighted}</code></pre>` +
      `</div>`
    );
  }

  function formatInlineFallback(text, currentDocPath, inlineCodeSlots) {
    let s = escapeHtml(text);

    // Restore inline code placeholders
    s = s.replace(/@@INLINECODE_(\d+)@@/g, (_, idx) => {
      return `<code>${escapeHtml(inlineCodeSlots[Number(idx)] || "")}</code>`;
    });

    // Images ![alt](src)
    s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g, (_, alt, src) => {
      return `<img src="${src}" alt="${alt}" />`;
    });

    // Links [label](href)
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g, (_, label, href) => {
      return buildLinkHtml(href, label, currentDocPath);
    });

    // Bold, Italic, Strikethrough
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    return s;
  }

  function buildLinkHtml(rawHref, labelHtml, currentDocPath) {
    const href = String(rawHref || "").trim();
    if (/^(https?:|mailto:)/i.test(href)) {
      return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${labelHtml}</a>`;
    }
    if (href.startsWith("#/")) {
      return `<a href="${escapeHtml(href)}">${labelHtml}</a>`;
    }
    if (href.startsWith("#")) {
      const anchor = href.slice(1);
      return `<a href="#/${encodeURIComponent(currentDocPath).replace(/%2F/g, "/")}?h=${encodeURIComponent(anchor)}" data-anchor-jump="${escapeHtml(anchor)}">${labelHtml}</a>`;
    }
    const [pathPart, hashPart] = href.split("#");
    if (pathPart.endsWith(".md") || !pathPart.includes(".")) {
      const resolved = resolveRelativePath(currentDocPath, pathPart);
      const hashQuery = hashPart ? `?h=${encodeURIComponent(hashPart)}` : "";
      return `<a href="#/${escapeHtml(resolved)}${hashQuery}" data-doc-link="${escapeHtml(resolved)}" data-doc-anchor="${escapeHtml(hashPart || "")}">${labelHtml}</a>`;
    }
    if (/^[a-z]+:/i.test(href)) return labelHtml;
    return `<a href="${escapeHtml(resolveImageSrc(href, currentDocPath))}" target="_blank" rel="noopener">${labelHtml}</a>`;
  }

  /* Built-in Zero-CDN Lightweight Markdown Renderer (Always works offline!) */
  function fallbackMarkdownToHtml(md, currentDocPath, codeBlocks, slugCounts) {
    const inlineCodeSlots = [];
    const protectInline = (line) =>
      line.replace(/`([^`\n]+)`/g, (_, code) => {
        const id = inlineCodeSlots.length;
        inlineCodeSlots.push(code);
        return `@@INLINECODE_${id}@@`;
      });

    const lines = md.split(/\r?\n/);
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const rawLine = lines[i];
      const trimmed = rawLine.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      // A raw HTML image can also appear in a chapter without Marked.
      if (/^<img\s/i.test(trimmed)) {
        const src = trimmed.match(/\bsrc\s*=\s*["']([^"']+)["']/i);
        const alt = trimmed.match(/\balt\s*=\s*["']([^"']*)["']/i);
        if (src) out.push(`<img src="${escapeHtml(src[1])}" alt="${escapeHtml(alt?.[1])}">`);
        i++;
        continue;
      }

      // Fenced code placeholder
      const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        const blk = codeBlocks[Number(codeMatch[1])];
        if (blk) out.push(renderCodeCard(blk.code, blk.lang));
        i++;
        continue;
      }

      // Display math placeholder
      if (/^@@MATHBLOCK_\d+@@$/.test(trimmed)) {
        out.push(trimmed);
        i++;
        continue;
      }

      // Horizontal rule
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
        out.push("<hr />");
        i++;
        continue;
      }

      // ATX Heading (# .. ######)
      const hMatch = rawLine.match(/^(#{1,6})\s+(.+?)\s*$/);
      if (hMatch) {
        const level = hMatch[1].length;
        const rawText = hMatch[2].replace(/\s+#+\s*$/, "");
        const id = slugify(rawText, slugCounts);
        const inner = formatInlineFallback(protectInline(rawText), currentDocPath, inlineCodeSlots);
        out.push(
          `<h${level} id="${escapeHtml(id)}">${inner}<a class="heading-anchor" href="#/${currentDocPath}?h=${encodeURIComponent(id)}" data-anchor-jump="${escapeHtml(id)}" aria-label="章节锚点">#</a></h${level}>`
        );
        i++;
        continue;
      }

      // MkDocs Admonition (!!! note "Title")
      const admMatch = rawLine.match(/^(?:!!!|\?\?\?\+?)\s+([a-zA-Z]+)(?:\s+"([^"]*)")?\s*$/);
      if (admMatch) {
        const kindKey = admMatch[1].toUpperCase();
        const meta = CALLOUT_META[kindKey] || CALLOUT_META.NOTE;
        const customTitle = admMatch[2] ? escapeHtml(admMatch[2]) : meta.label;
        i++;
        const bodyLines = [];
        while (i < lines.length && (lines[i].startsWith("    ") || lines[i].startsWith("\t") || !lines[i].trim())) {
          bodyLines.push(lines[i].replace(/^(?:    |\t)/, ""));
          i++;
        }
        const bodyHtml = fallbackMarkdownToHtml(bodyLines.join("\n"), currentDocPath, codeBlocks, slugCounts);
        out.push(
          `<div class="callout ${meta.cls}"><div class="callout-title">${meta.icon}<span>${customTitle}</span></div><div class="callout-content">${bodyHtml}</div></div>`
        );
        continue;
      }

      // Blockquote & GFM Alerts (> [!NOTE] ...)
      if (trimmed.startsWith(">")) {
        const bqLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          bqLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        const alertMatch = bqLines[0] && bqLines[0].match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION|DANGER)\]\s*(.*)$/i);
        if (alertMatch) {
          const kind = alertMatch[1].toUpperCase();
          const meta = CALLOUT_META[kind] || CALLOUT_META.NOTE;
          const extraTitle = alertMatch[2] ? `${meta.label} · ${escapeHtml(alertMatch[2])}` : meta.label;
          const innerHtml = fallbackMarkdownToHtml(bqLines.slice(1).join("\n"), currentDocPath, codeBlocks, slugCounts);
          out.push(
            `<div class="callout ${meta.cls}"><div class="callout-title">${meta.icon}<span>${extraTitle}</span></div><div class="callout-content">${innerHtml}</div></div>`
          );
        } else {
          const innerHtml = fallbackMarkdownToHtml(bqLines.join("\n"), currentDocPath, codeBlocks, slugCounts);
          out.push(`<blockquote>${innerHtml}</blockquote>`);
        }
        continue;
      }

      // GFM Table
      if (
        trimmed.includes("|") &&
        i + 1 < lines.length &&
        /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i + 1])
      ) {
        const splitRow = (rowStr) => {
          let r = rowStr.trim();
          if (r.startsWith("|")) r = r.slice(1);
          if (r.endsWith("|")) r = r.slice(0, -1);
          return r.split("|").map((c) => c.trim());
        };
        const headers = splitRow(lines[i]);
        const aligns = splitRow(lines[i + 1]).map((sep) => {
          if (sep.startsWith(":") && sep.endsWith(":")) return "center";
          if (sep.endsWith(":")) return "right";
          return "left";
        });
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          rows.push(splitRow(lines[i]));
          i++;
        }
        const thHtml = headers
          .map((h, idx) => `<th style="text-align:${aligns[idx] || "left"}">${formatInlineFallback(protectInline(h), currentDocPath, inlineCodeSlots)}</th>`)
          .join("");
        const trHtml = rows
          .map((cols) => {
            const tds = headers
              .map((_, idx) => `<td style="text-align:${aligns[idx] || "left"}">${formatInlineFallback(protectInline(cols[idx] || ""), currentDocPath, inlineCodeSlots)}</td>`)
              .join("");
            return `<tr>${tds}</tr>`;
          })
          .join("");
        out.push(`<div class="table-wrap"><table><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`);
        continue;
      }

      // Unordered or Ordered Lists
      const ulMatch = rawLine.match(/^(\s*)([-*+])\s+(.+)$/);
      const olMatch = rawLine.match(/^(\s*)(\d+)\.\s+(.+)$/);
      if (ulMatch || olMatch) {
        const isOrdered = Boolean(olMatch);
        const tag = isOrdered ? "ol" : "ul";
        const items = [];
        while (i < lines.length) {
          const lineNow = lines[i];
          const mNow = isOrdered
            ? lineNow.match(/^(\s*)\d+\.\s+(.+)$/)
            : lineNow.match(/^(\s*)[-*+]\s+(.+)$/);
          if (!mNow) break;
          items.push(`<li>${formatInlineFallback(protectInline(mNow[2]), currentDocPath, inlineCodeSlots)}</li>`);
          i++;
        }
        out.push(`<${tag}>${items.join("")}</${tag}>`);
        continue;
      }

      // Standard Paragraph
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !lines[i].trim().startsWith("#") &&
        !lines[i].trim().startsWith(">") &&
        !lines[i].trim().startsWith("@@CODEBLOCK_") &&
        !lines[i].trim().startsWith("@@MATHBLOCK_") &&
        !/^(-{3,}|\*{3,}|_{3,})$/.test(lines[i].trim()) &&
        !/^(\s*)([-*+]|\d+\.)\s+/.test(lines[i])
      ) {
        paraLines.push(formatInlineFallback(protectInline(lines[i].trim()), currentDocPath, inlineCodeSlots));
        i++;
      }
      if (paraLines.length) {
        out.push(`<p>${paraLines.join(" ")}</p>`);
      } else {
        i++;
      }
    }

    return out.join("\n");
  }

  /* Master Markdown -> HTML Renderer (Marked.js when online, Built-in Fallback when offline) */
  function renderMarkdownDocument(rawMd, currentDocPath) {
    // 1. Strip YAML frontmatter if present
    let text = String(rawMd || "").replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, "");

    // 2. Protect fenced code blocks (3 or 4 backticks / tildes) so math inside code is untouched
    const codeBlocks = [];
    text = text.replace(/^( {0,3})(`{3,4}|~{3,4})([^\n`~]*)\r?\n([\s\S]*?)^\1\2[ \t]*$/gm, (_, indent, _fence, lang, code) => {
      const id = codeBlocks.length;
      const body = code.replace(/\r?\n$/, "").split("\n")
        .map((line) => line.startsWith(indent) ? line.slice(indent.length) : line).join("\n");
      codeBlocks.push({ lang: lang.trim(), code: body });
      return `\n${indent}@@CODEBLOCK_${id}@@\n`;
    });

    // 3. Convert MkDocs-style admonitions (!!! note "Title") into GFM callouts (> [!NOTE] Title)
    text = text.replace(
      /^(?:!!!|\?\?\?\+?)\s+(note|tip|important|warning|caution|danger)(?:\s+"([^"]*)")?\r?\n((?:(?:    |\t).*\r?\n|\r?\n)+)/gim,
      (_, kind, title, body) => {
        const cleanBody = body
          .replace(/\r?\n$/, "")
          .split(/\r?\n/)
          .map((l) => `> ${l.replace(/^(?:    |\t)/, "")}`)
          .join("\n");
        return `> [!${kind.toUpperCase()}] ${title || ""}\n${cleanBody}\n\n`;
      }
    );

    // 4. Protect inline code spans temporarily while extracting math formulas
    const tempInlineCodes = [];
    text = text.replace(/`([^`\n]+)`/g, (_, c) => {
      const id = tempInlineCodes.length;
      tempInlineCodes.push(c);
      return `@@TMPINLINE_${id}@@`;
    });

    // 5. Extract Display Math ($$...$$) and Inline Math ($...$)
    const mathBlocks = [];
    text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => {
      const id = mathBlocks.length;
      mathBlocks.push({ display: true, expr: expr.trim() });
      return `\n@@MATHBLOCK_${id}@@\n`;
    });
    text = text.replace(/(^|[^\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (match, prefix, expr) => {
      if (/^\d[\d,.]*$/.test(expr.trim())) return match;
      const id = mathBlocks.length;
      mathBlocks.push({ display: false, expr: expr.trim() });
      return `${prefix}@@MATHINLINE_${id}@@`;
    });

    // Restore inline code spans
    text = text.replace(/@@TMPINLINE_(\d+)@@/g, (_, idx) => `\`${tempInlineCodes[Number(idx)]}\``);

    const slugCounts = new Map();
    let html = "";

    // 6. Parse Markdown via Marked.js if loaded, else via built-in offline renderer
    if (window.marked && typeof window.marked.Renderer === "function") {
      try {
        const renderer = new window.marked.Renderer();
        renderer.code = (code, lang) => renderCodeCard(code, lang);
        renderer.heading = function (tokenOrText, maybeLevel, maybeRaw) {
          let rawText = "";
          let depth = 2;
          let renderedInner = "";
          if (typeof tokenOrText === "object" && tokenOrText !== null) {
            rawText = tokenOrText.text || "";
            depth = tokenOrText.depth || 2;
            renderedInner = this.parser ? this.parser.parseInline(tokenOrText.tokens) : escapeHtml(rawText);
          } else {
            rawText = String(maybeRaw || tokenOrText || "");
            depth = Number(maybeLevel) || 2;
            renderedInner = String(tokenOrText || "");
          }
          const id = slugify(rawText, slugCounts);
          return `<h${depth} id="${escapeHtml(id)}">${renderedInner}<a class="heading-anchor" href="#/${currentDocPath}?h=${encodeURIComponent(id)}" data-anchor-jump="${escapeHtml(id)}" aria-label="章节锚点">#</a></h${depth}>`;
        };

        renderer.link = function (hrefOrToken, maybeTitle, maybeText) {
          let href = "";
          let label = "";
          if (typeof hrefOrToken === "object" && hrefOrToken !== null) {
            href = hrefOrToken.href || "";
            label = this.parser ? this.parser.parseInline(hrefOrToken.tokens) : escapeHtml(hrefOrToken.text || "");
          } else {
            href = String(hrefOrToken || "");
            label = String(maybeText || "");
          }
          return buildLinkHtml(href, label, currentDocPath);
        };

        renderer.table = function (headerOrToken, maybeBody) {
          if (typeof headerOrToken === "object" && headerOrToken !== null && window.marked.Renderer.prototype.table) {
            const innerTable = window.marked.Renderer.prototype.table.call(this, headerOrToken);
            return `<div class="table-wrap">${innerTable}</div>`;
          }
          return `<div class="table-wrap"><table><thead>${headerOrToken}</thead><tbody>${maybeBody || ""}</tbody></table></div>`;
        };

        renderer.blockquote = function (quoteOrToken) {
          let inner = "";
          if (typeof quoteOrToken === "object" && quoteOrToken !== null) {
            inner = this.parser ? this.parser.parse(quoteOrToken.tokens) : escapeHtml(quoteOrToken.text || "");
          } else {
            inner = String(quoteOrToken || "");
          }
          const alertRegex = /^\s*<p>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION|DANGER)\](?:[ \t]+([^\n<]*))?(?:\n|<br\s*\/?>)?/i;
          const m = inner.match(alertRegex);
          if (m) {
            const kind = m[1].toUpperCase();
            const meta = CALLOUT_META[kind] || CALLOUT_META.NOTE;
            const customSuffix = (m[2] || "").trim();
            const title = customSuffix ? `${meta.label} · ${customSuffix}` : meta.label;
            const cleaned = inner.replace(alertRegex, "<p>").replace(/<p>\s*<\/p>/, "");
            return `<div class="callout ${meta.cls}"><div class="callout-title">${meta.icon}<span>${title}</span></div><div class="callout-content">${cleaned}</div></div>`;
          }
          return `<blockquote>${inner}</blockquote>`;
        };

        html = window.marked.parse(text, { gfm: true, breaks: false, renderer });
      } catch (_) {
        html = fallbackMarkdownToHtml(text, currentDocPath, codeBlocks, slugCounts);
      }
    } else {
      html = fallbackMarkdownToHtml(text, currentDocPath, codeBlocks, slugCounts);
    }

    // 7. Restore protected Code Blocks (including Mermaid cards)
    html = html.replace(/(?:<p>\s*)?@@CODEBLOCK_(\d+)@@(?:\s*<\/p>)?/g, (_, idx) => {
      const blk = codeBlocks[Number(idx)];
      return blk ? renderCodeCard(blk.code, blk.lang) : "";
    });

    // 8. Restore Math Blocks & Inline Math via KaTeX (with offline fallback)
    const renderMathExpr = (expr, displayMode) => {
      if (window.katex && typeof window.katex.renderToString === "function") {
        try {
          const rendered = window.katex.renderToString(expr, {
            displayMode,
            throwOnError: false,
            strict: "ignore"
          });
          return displayMode ? `<div class="math-block">${rendered}</div>` : rendered;
        } catch (_) {}
      }
      return displayMode
        ? `<div class="math-block"><code class="math-fallback-block">${escapeHtml(expr)}</code></div>`
        : `<code class="math-fallback-inline">${escapeHtml(expr)}</code>`;
    };

    html = html.replace(/(?:<p>\s*)?@@MATHBLOCK_(\d+)@@(?:\s*<\/p>)?/g, (_, idx) => {
      const item = mathBlocks[Number(idx)];
      return item ? renderMathExpr(item.expr, true) : "";
    });
    html = html.replace(/@@MATHINLINE_(\d+)@@/g, (_, idx) => {
      const item = mathBlocks[Number(idx)];
      return item ? renderMathExpr(item.expr, false) : "";
    });

    return html;
  }

  /* ------------------------------------------------------------------------
     6. Post-Render Enhancements: Mermaid Rendering, Copy Buttons, TOC, Pager
     ------------------------------------------------------------------------ */

  // Escape punctuation only within labels where the Mermaid grammar treats it as syntax.
  function mermaidSource(raw) {
    let src = raw.replace(/\\n/g, "<br/>");
    if (/^\s*stateDiagram/.test(src)) {
      src = src.replace(/(:\s*)"([^"\n]+)"\s*$/gm, (_, prefix, label) =>
        prefix + label.replace(/:/g, "："));
    } else if (/^\s*sequenceDiagram/.test(src)) {
      src = src.replace(/(:[^\n]*)/g, (label) => label.replace(/;/g, "#59;"));
    }
    return src;
  }

  let diagramEpoch = 0;
  let diagramObserver = null;
  async function renderMermaidDiagrams() {
    const epoch = ++diagramEpoch;
    if (diagramObserver) {
      diagramObserver.disconnect();
      diagramObserver = null;
    }
    const stages = Array.from(document.querySelectorAll(".mermaid-stage[data-mermaid-src]"));
    if (!stages.length || !window.mermaid) return;
    const dark = document.documentElement.dataset.theme === "dark";
    const colors = getComputedStyle(document.documentElement);
    const color = (key) => colors.getPropertyValue(`--${key}`).trim();
    const text = color("text-primary"), line = color("text-muted");
    const surface = color("bg-surface"), node = color("accent-soft");
    const border = color("diagram-border"), group = color("bg-subtle");
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: "base",
      themeVariables: {
        darkMode: dark, background: surface, textColor: text, lineColor: line,
        fontFamily: "Inter, 'PingFang SC', 'Noto Sans SC', system-ui, sans-serif",
        primaryColor: node, primaryBorderColor: border, primaryTextColor: text,
        secondaryColor: surface, secondaryBorderColor: border, secondaryTextColor: text,
        tertiaryColor: group, tertiaryBorderColor: border, tertiaryTextColor: text,
        clusterBkg: group, clusterBorder: border, edgeLabelBackground: surface,
        actorBkg: node, actorBorder: border, actorTextColor: text, actorLineColor: line,
        signalColor: line, signalTextColor: text, labelBoxBkgColor: group,
        labelBoxBorderColor: border, labelTextColor: text, loopTextColor: text,
        noteBkgColor: group, noteTextColor: text, noteBorderColor: border,
        activationBkgColor: node, activationBorderColor: border,
        xyChart: { backgroundColor: surface, titleColor: text, xAxisLabelColor: text,
          yAxisLabelColor: text, yAxisTitleColor: text, xAxisTitleColor: text,
          xAxisLineColor: line, yAxisLineColor: line, plotColorPalette: `${border},${color("accent-primary")}` }
      },
      flowchart: { useMaxWidth: true, htmlLabels: true, curve: "basis" }
    });

    let counter = 0;
    const pending = [];
    const queued = new Set();
    let pumping = false;

    const pump = async () => {
      if (pumping) return;
      pumping = true;
      try {
        while (pending.length) {
          if (epoch !== diagramEpoch) return;
          const stage = pending.shift();
          if (!stage || !stage.isConnected) continue;
          const src = decodeURIComponent(stage.dataset.mermaidSrc);
          const id = `at-diagram-${epoch}-${counter++}`;
          const button = stage.closest(".mermaid-card")?.querySelector("[data-zoom-mermaid]");
          try {
            const result = await window.mermaid.render(id, mermaidSource(src));
            if (epoch !== diagramEpoch) return;
            stage.innerHTML = result.svg;
            if (button) button.disabled = false;
          } catch (_) {
            document.getElementById(`d${id}`)?.remove();
            if (epoch !== diagramEpoch) return;
            stage.innerHTML = `<pre class="mermaid-fallback-pre">${escapeHtml(src)}</pre>`;
            if (button) button.disabled = true;
          }
        }
      } finally {
        pumping = false;
      }
    };

    const enqueue = (stage) => {
      if (queued.has(stage)) return;
      queued.add(stage);
      pending.push(stage);
      pump();
    };

    if ("IntersectionObserver" in window && stages.length > 6) {
      // Eagerly render top 4 diagrams for instant first paint; lazily render the rest near viewport
      stages.slice(0, 4).forEach(enqueue);
      diagramObserver = new IntersectionObserver(
        (entries) => {
          if (epoch !== diagramEpoch) return;
          for (const entry of entries) {
            if (entry.isIntersecting) {
              diagramObserver.unobserve(entry.target);
              enqueue(entry.target);
            }
          }
        },
        { rootMargin: "900px 0px" }
      );
      stages.slice(4).forEach((s) => diagramObserver.observe(s));
    } else {
      stages.forEach(enqueue);
    }
  }

  // Markdown lives in chapter directories, but the portal always runs at the docs root.
  function resolveImageSrc(src, docPath) {
    if (/^(?:[a-z]+:|\/\/|#)/i.test(src)) return src;
    const asset = src.match(/^(?:\.{0,2}\/)*(assets\/svg\/.+)$/i);
    if (asset) return new URL(asset[1], siteRoot).href;
    return docPath ? new URL(src, new URL(docPath, siteRoot)).href : src;
  }

  function enhanceArticle(article, docPath) {
    article.querySelectorAll("img[src]").forEach((img) => {
      const src = resolveImageSrc(img.getAttribute("src"), docPath);
      if (src !== img.getAttribute("src")) img.src = src;
      if (!/\.svg(?:[?#]|$)/i.test(src) || img.closest("a, button")) return;
      img.classList.add("at-figure");
      img.tabIndex = 0;
      img.setAttribute("role", "button");
      img.setAttribute("aria-haspopup", "dialog");
      img.setAttribute("aria-label", `放大查看${img.alt || "图表"}`);
      img.title = "放大查看";
    });

    for (const table of article.querySelectorAll("table")) {
      for (const row of table.querySelectorAll("tbody tr")) {
        for (const cell of row.cells) {
          if (/^[~≈<>≤≥±+-]?\s*\d[\d,.:~–\s]*(?:%|×|x|[KMGT]?i?B(?:\/s)?|[μmn]?s|TFLOPS|倍|卡)?$/i.test(cell.textContent.trim())) {
            cell.classList.add("numeric");
          }
        }
      }
    }

    const panorama = article.querySelector('img[src$="/fullstack-rsi-panorama.svg"]');
    if (!panorama || !article.querySelector("h2 + p + ul")) return;
    const links = new Map();
    article.querySelectorAll("tbody tr").forEach((row) => {
      const link = row.querySelector("a");
      if (link) links.set(row.cells[0].textContent.trim(), link);
    });
    if (!links.has("6.5")) return;
    article.classList.add("at-home");
    const paths = article.querySelector("h2 + p + ul");
    if (paths.classList.contains("at-paths")) return;
    article.querySelector("blockquote strong")?.insertAdjacentHTML("afterbegin", icon("info"));
    paths.classList.add("at-paths");
    Array.from(paths.children).forEach((li, i) => {
      const route = li.textContent.match(/\d\.\d(?: → \d\.\d)+$/);
      if (!route) return;
      const title = li.querySelector("strong");
      if (!title) return;
      const summary = li.textContent.slice(title.textContent.length, route.index).trim();
      const [time, description] = summary.replace(/^· /, "").split("。");
      const sequence = route[0].split(" → ").map((code) => {
        const link = links.get(code);
        return link ? `<a href="${escapeHtml(link.getAttribute("href"))}" title="${escapeHtml(link.textContent)}" aria-label="${escapeHtml(code + ' ' + link.textContent)}">${code}</a>` : code;
      });
      li.innerHTML = `<div>${icon(["chip", "layers", "server", "cycle"][i])}<strong>${escapeHtml(title.textContent)}</strong><small>${escapeHtml(time)}</small></div>` +
        `<p>${escapeHtml(description)}。</p><div class="at-sequence">${sequence.join(icon("next"))}</div>`;
    });
  }

  function buildRightToc() {
    const tocList = document.getElementById("toc-list");
    const article = document.getElementById("markdown-root");
    if (!tocList || !article) return;

    if (state.scrollSpyObserver) {
      state.scrollSpyObserver.disconnect();
      state.scrollSpyObserver = null;
    }

    const headings = Array.from(article.querySelectorAll("h2[id], h3[id], h4[id]"));
    if (!headings.length) {
      tocList.innerHTML = `<li style="padding:6px 12px;font-size:0.78rem;color:var(--text-faint);">本页无二级章节标题</li>`;
      return;
    }

    // Keep left 3-level sidebar synced with live DOM headings (H2 & H3)
    const liveSubHeadings = headings
      .filter((h) => h.tagName.toLowerCase() !== "h4")
      .map((h) => ({
        level: h.tagName.toLowerCase() === "h2" ? 2 : 3,
        text: (h.textContent || "").replace(/#$/, "").trim(),
        slug: h.getAttribute("id")
      }));
    if (liveSubHeadings.length) {
      state.chapterHeadings.set(state.currentPath, liveSubHeadings);
      renderSidebar();
    }

    tocList.innerHTML = headings
      .map((h) => {
        const id = h.getAttribute("id");
        const label = (h.textContent || "").replace(/#$/, "").trim();
        const tag = h.tagName.toLowerCase();
        const levelCls = tag === "h4" ? "toc-h4" : (tag === "h3" ? "toc-h3" : "toc-h2");
        return `<li><a class="toc-link ${levelCls}" href="#/${state.currentPath}?h=${encodeURIComponent(id)}" data-anchor-jump="${escapeHtml(id)}" data-toc-target="${escapeHtml(id)}">${escapeHtml(label)}</a></li>`;
      })
      .join("");

    const tocLinks = new Map();
    tocList.querySelectorAll("[data-toc-target]").forEach((el) => {
      tocLinks.set(el.getAttribute("data-toc-target"), el);
    });

    const setActiveHeading = (id) => {
      tocLinks.forEach((link, key) => {
        link.classList.toggle("active", key === id);
      });
      document.querySelectorAll("#sidebar-nav .nav-sub-link").forEach((el) => {
        el.classList.toggle("active", el.getAttribute("data-sub-slug") === id);
      });
    };

    setActiveHeading(headings[0].id);

    if ("IntersectionObserver" in window) {
      state.scrollSpyObserver = new IntersectionObserver(
        (entries) => {
          const visible = entries
            .filter((e) => e.isIntersecting)
            .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          if (visible.length > 0) {
            setActiveHeading(visible[0].target.id);
          }
        },
        { rootMargin: "-72px 0px -68% 0px", threshold: [0, 1] }
      );
      headings.forEach((h) => state.scrollSpyObserver.observe(h));
    }
  }

  function buildPrevNextPager(docPath) {
    const pagerEl = document.getElementById("chapter-pager");
    if (!pagerEl) return;

    const currentEntry = CHAPTER_BY_PATH.get(docPath);
    if (!currentEntry) {
      pagerEl.innerHTML = "";
      return;
    }

    const prev = currentEntry.index > 0 ? FLAT_CHAPTERS[currentEntry.index - 1] : null;
    const next = currentEntry.index < FLAT_CHAPTERS.length - 1 ? FLAT_CHAPTERS[currentEntry.index + 1] : null;

    const prevHtml = prev
      ? `<a class="pager-card pager-prev" href="#/${prev.path}">` +
        `<span class="pager-label">${icon("prev")} 上一章</span>` +
        `<span class="pager-title">${escapeHtml(prev.code !== "HOME" ? `${prev.code} ${prev.title}` : prev.title)}</span>` +
        `<span class="pager-part">${escapeHtml(prev.partTitle)}</span>` +
        `</a>`
      : `<div></div>`;

    const nextHtml = next
      ? `<a class="pager-card pager-next" href="#/${next.path}">` +
        `<span class="pager-label">下一章 ${icon("next")}</span>` +
        `<span class="pager-title">${escapeHtml(`${next.code} ${next.title}`)}</span>` +
        `<span class="pager-part">${escapeHtml(next.partTitle)}</span>` +
        `</a>`
      : `<div></div>`;

    pagerEl.innerHTML = prevHtml + nextHtml;
  }

  /* ------------------------------------------------------------------------
     7. Left Collapsible Sidebar Rendering
     ------------------------------------------------------------------------ */
  function loadCollapsedState() {
    try {
      const raw = localStorage.getItem(COLLAPSED_KEY);
      if (raw) {
        const arr = JSON.parse(raw);
        if (Array.isArray(arr)) state.collapsedParts = new Set(arr);
      }
    } catch (_) {}
  }

  function saveCollapsedState() {
    try {
      localStorage.setItem(COLLAPSED_KEY, JSON.stringify(Array.from(state.collapsedParts)));
    } catch (_) {}
  }

  function renderSidebar() {
    const navRoot = document.getElementById("sidebar-nav");
    if (!navRoot) return;

    const activeEntry = CHAPTER_BY_PATH.get(state.currentPath);
    if (activeEntry && !activeEntry.isHome) {
      state.collapsedParts.delete(activeEntry.partId);
    }

    const htmlParts = [];
    for (const group of NAV_TREE) {
      if (group.isHome) {
        const homeCh = group.chapters[0];
        const isActive = state.currentPath === homeCh.path;
        htmlParts.push(
          `<a class="sidebar-home-link ${isActive ? "active" : ""}" href="#/${homeCh.path}">` +
          `${icon("home")}<span>手册首页</span>` +
          `</a>`
        );
        continue;
      }

      const isCollapsed = state.collapsedParts.has(group.partId);
      const itemsHtml = group.chapters
        .map((ch) => {
          const isActive = state.currentPath === ch.path;
          const subs = (state.chapterHeadings.get(ch.path) || []).filter((h) => h.level === 2 || h.level === 3);
          const hasSubs = subs.length > 0;
          const isExpanded = hasSubs && state.expandedChapters.has(ch.path);
          const toggleBtn = hasSubs
            ? `<button type="button" class="nav-chapter-toggle" data-toggle-chapter="${escapeHtml(ch.path)}" aria-expanded="${isExpanded}" aria-label="展开或收起本章小节">` +
              `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><polyline points="6 9 12 15 18 9"></polyline></svg>` +
              `</button>`
            : "";
          const subListHtml = hasSubs
            ? `<ul class="nav-sub-items">${subs
                .map((s) => {
                  const cls = s.level === 2 ? "nav-sub-h2" : "nav-sub-h3";
                  const href = `#/${ch.path}?h=${encodeURIComponent(s.slug)}`;
                  const jumpAttr = isActive ? ` data-anchor-jump="${escapeHtml(s.slug)}"` : "";
                  return (
                    `<li><a class="nav-sub-link ${cls}" href="${href}" data-sub-slug="${escapeHtml(s.slug)}" title="${escapeHtml(s.text)}"${jumpAttr}>${escapeHtml(s.text)}</a></li>`
                  );
                })
                .join("")}</ul>`
            : "";
          return (
            `<li class="nav-chapter-item ${isExpanded ? "" : "ch-collapsed"}" data-chapter-path="${escapeHtml(ch.path)}">` +
            `<div class="nav-item-row">` +
            `<a class="nav-item-link ${isActive ? "active" : ""}" href="#/${ch.path}">` +
            `<span class="nav-item-code">${escapeHtml(ch.code)}</span>` +
            `<span>${escapeHtml(ch.title)}</span>` +
            `</a>` +
            `${toggleBtn}` +
            `</div>` +
            `${subListHtml}` +
            `</li>`
          );
        })
        .join("");

      htmlParts.push(
        `<div class="nav-group ${isCollapsed ? "collapsed" : ""}" data-part-id="${escapeHtml(group.partId)}">` +
        `<button type="button" class="nav-group-header" data-toggle-part="${escapeHtml(group.partId)}" aria-expanded="${!isCollapsed}">` +
        `<span>${escapeHtml(group.partTitle)}</span>` +
        `<svg class="nav-group-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"><polyline points="6 9 12 15 18 9"></polyline></svg>` +
        `</button>` +
        `<ul class="nav-group-items">${itemsHtml}</ul>` +
        `</div>`
      );
    }

    navRoot.innerHTML = htmlParts.join("");
    const active = navRoot.querySelector("a.active");
    if (active) {
      active.setAttribute("aria-current", "page");
      const rail = navRoot.parentElement;
      const top = active.getBoundingClientRect().top - rail.getBoundingClientRect().top;
      if (top < 0 || top + active.offsetHeight > rail.clientHeight) {
        rail.scrollTop += top - rail.clientHeight / 2;
      }
    }
  }

  /* ------------------------------------------------------------------------
     8. Document Loading & Hash / Query Routing
     ------------------------------------------------------------------------ */
  function parseRouteFromLocation() {
    const urlParams = new URLSearchParams(window.location.search);
    const queryDoc = urlParams.get("doc");
    const rawHash = window.location.hash || "";

    if (rawHash.startsWith("#/") || rawHash.endsWith(".md") || rawHash.includes(".md?")) {
      const stripped = rawHash.replace(/^#\/?/, "");
      const [pathAndMaybeAnchor, queryStr] = stripped.split("?");
      const [docPart, inlineAnchor] = pathAndMaybeAnchor.split("#");
      const q = new URLSearchParams(queryStr || "");
      const decode = (value) => {
        try { return decodeURIComponent(value); } catch (_) { return value; }
      };
      return {
        docPath: normalizeDocPath(decode(docPart || "index.md")),
        anchor: q.get("h") || decode(inlineAnchor || "")
      };
    }

    if (queryDoc) {
      return {
        docPath: normalizeDocPath(queryDoc),
        anchor: rawHash.replace(/^#/, "")
      };
    }

    return { docPath: "index.md", anchor: "" };
  }

  async function fetchMarkdownText(docPath) {
    if (state.docCache.has(docPath)) {
      return state.docCache.get(docPath);
    }
    const resp = await fetch(docPath, { cache: "no-cache" });
    if (!resp.ok) {
      const err = new Error(`HTTP ${resp.status}`);
      err.status = resp.status;
      throw err;
    }
    const text = await resp.text();
    state.docCache.set(docPath, text);
    return text;
  }

  async function loadRoute() {
    const routeId = ++state.routeId;
    const { docPath, anchor } = parseRouteFromLocation();
    document.querySelectorAll("dialog[open]").forEach((dialog) => dialog.close());
    state.currentPath = docPath;
    state.expandedChapters.add(docPath);
    renderSidebar();
    closeMobileSidebar();

    const mdRoot = document.getElementById("markdown-root");
    const breadcrumbEl = document.getElementById("doc-breadcrumb");
    const readingBadgeEl = document.getElementById("reading-time-badge");
    const meta = CHAPTER_BY_PATH.get(docPath);
    breadcrumbEl.textContent = meta?.isHome ? "手册导览　/　45 章" : (meta ? `${meta.partTitle}　/　${meta.code}` : "章节导航");
    if (mdRoot) {
      mdRoot.classList.remove("at-home");
      mdRoot.innerHTML = `<div class="loading-skeleton"><span class="spinner"></span><span>正在加载章节 ${escapeHtml(docPath)} ...</span></div>`;
    }

    try {
      if (!meta) throw new Error("未收录的章节路径");
      const rawMd = await fetchMarkdownText(docPath);
      if (routeId !== state.routeId) return;
      const stats = computeReadingStats(rawMd);
      if (readingBadgeEl) {
        readingBadgeEl.innerHTML = `${icon("clock")}约 ${stats.minutes} 分钟`;
      }
      document.title = meta
        ? `${meta.title} — AutoTango v5.2 全栈昇腾 RSI 文档`
        : `${docPath} — AutoTango v5.2 文档`;

      if (mdRoot) {
        const template = document.createElement("template");
        template.innerHTML = renderMarkdownDocument(rawMd, docPath);
        // Resolve image URLs before insertion to avoid fetching an incorrect path.
        template.content.querySelectorAll("img[src]").forEach((img) => {
          img.src = resolveImageSrc(img.getAttribute("src"), docPath);
        });
        mdRoot.replaceChildren(template.content);
        enhanceArticle(mdRoot, docPath);
      }
      buildRightToc();
      buildPrevNextPager(docPath);
      window.scrollTo({ top: 0, behavior: "instant" });
      await renderMermaidDiagrams();
      if (routeId !== state.routeId) return;
      if (anchor) scrollToHeading(anchor);
      updateReadingProgress();
    } catch (err) {
      if (routeId !== state.routeId) return;
      document.title = "无法打开章节 — AutoTango v5.2";
      const isFileProtocol = window.location.protocol === "file:";
      const msgHtml = isFileProtocol
        ? `<div class="callout callout-important">` +
          `<div class="callout-title">${icon("tip")}<span>启动本地预览</span></div>` +
          `<div class="callout-content">` +
          `<p>浏览器无法直接读取本地 Markdown 章节，请在仓库根目录启动 HTTP 服务。</p>` +
          renderCodeCard("python3 -m http.server -d docs 8080\n# 然后在浏览器访问 http://localhost:8080", "bash") +
          `</div></div>`
        : `<div class="callout callout-warning">` +
          `<div class="callout-title">${icon("warning")}<span>无法打开章节（${escapeHtml(docPath)}）</span></div>` +
          `<div class="callout-content">` +
          `<p>未能读取 <code>docs/${escapeHtml(docPath)}</code>（${escapeHtml(err.message || "404")}）。请核对地址，或从目录重新选择章节。</p>` +
          `<p><a href="#/index.md">返回手册首页</a></p>` +
          `</div></div>`;
      if (mdRoot) mdRoot.innerHTML = msgHtml;
      if (readingBadgeEl) readingBadgeEl.textContent = "待加载";
      buildRightToc();
      buildPrevNextPager(docPath);
    }
  }

  function scrollToHeading(anchorId) {
    if (!anchorId) return;
    const target = document.getElementById(anchorId);
    if (target) {
      target.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block: "start" });
    }
  }

  /* ------------------------------------------------------------------------
     9. Instant Cmd/Ctrl + K Full-Text Chinese + English Search Modal
     ------------------------------------------------------------------------ */

  async function ensureSearchIndexLoaded() {
    if (state.searchIndex) return;
    const indexed = new Map();
    try {
      const resp = await fetch("assets/search-index.json", { cache: "no-cache" });
      if (resp.ok) {
        const payload = await resp.json();
        for (const doc of payload.documents) {
          if (doc.available !== false) indexed.set(doc.path, doc);
        }
      }
    } catch (_) {}

    // An older or partial index should not hide a newly published chapter.
    state.searchIndex = await Promise.all(FLAT_CHAPTERS.map(async (ch) => {
      const doc = indexed.get(ch.path);
      if (doc && !state.docCache.has(ch.path) && !ch.isHome) {
        return { ...doc, title: ch.title, part: ch.partTitle };
      }
      let raw;
      try {
        raw = await fetchMarkdownText(ch.path);
      } catch (_) {
        return null;
      }
      const content = raw.replace(/```[\s\S]*?```/g, " ").replace(/!?\[([^\]]+)\]\([^)]+\)/g, "$1")
        .replace(/[#*`|]/g, "").replace(/\s+/g, " ").trim();
      return { ...ch, part: ch.partTitle, content, excerpt: content.slice(0, 140), headings: [] };
    }));
    state.searchIndex = state.searchIndex.filter(Boolean);
  }

  function highlightQueryTerms(text, tokens) {
    let safe = escapeHtml(text);
    for (const tok of tokens) {
      if (!tok) continue;
      const escapedTok = tok.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      safe = safe.replace(new RegExp(`(${escapedTok})`, "gi"), "<mark>$1</mark>");
    }
    return safe;
  }

  function runSearchQuery(rawQuery) {
    const docs = state.searchIndex || [];
    const q = String(rawQuery || "").trim().toLowerCase();
    if (!q) {
      // Default curated view: show top chapters across Parts 0-7
      return docs.slice(0, 14).map((d) => ({
        doc: d,
        heading: null,
        snippet: escapeHtml((d.excerpt || d.title || "").slice(0, 140)),
        score: 1
      }));
    }

    const tokens = q.split(/\s+/).filter(Boolean);
    const scored = [];

    for (const d of docs) {
      const titleLc = String(d.title || "").toLowerCase();
      const partLc = String(d.part || "").toLowerCase();
      const bodyLc = String(d.content || d.excerpt || "").toLowerCase();
      const headings = Array.isArray(d.headings) ? d.headings : [];

      let score = 0;
      let matchedAll = true;
      let bestHeading = null;

      for (const tok of tokens) {
        let tokenHit = false;
        if (titleLc.includes(tok)) {
          score += 35;
          tokenHit = true;
        }
        if (partLc.includes(tok)) {
          score += 10;
          tokenHit = true;
        }
        for (const h of headings) {
          const hText = String(h.text || h || "").toLowerCase();
          if (hText.includes(tok)) {
            score += 22;
            tokenHit = true;
            if (!bestHeading) bestHeading = h;
            break;
          }
        }
        const bodyIdx = bodyLc.indexOf(tok);
        if (bodyIdx !== -1) {
          score += 8;
          tokenHit = true;
        }
        if (!tokenHit) {
          matchedAll = false;
          break;
        }
      }

      if (!matchedAll || score <= 0) continue;

      // Extract contextual excerpt around first match
      const rawSource = String(d.content || d.excerpt || d.title || "");
      const firstIdx = rawSource.toLowerCase().indexOf(tokens[0]);
      let windowText = "";
      if (firstIdx >= 0) {
        const start = Math.max(0, firstIdx - 42);
        const end = Math.min(rawSource.length, firstIdx + 115);
        windowText = (start > 0 ? "…" : "") + rawSource.slice(start, end) + (end < rawSource.length ? "…" : "");
      } else {
        windowText = (d.excerpt || "").slice(0, 140);
      }

      scored.push({
        doc: d,
        heading: bestHeading,
        snippet: highlightQueryTerms(windowText, tokens),
        titleHtml: highlightQueryTerms(
          `${d.code && d.code !== "HOME" ? d.code + " · " : ""}${d.title}${bestHeading && bestHeading.text ? " › " + bestHeading.text : ""}`,
          tokens
        ),
        score
      });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, 20);
  }

  function renderSearchResults(query) {
    const container = document.getElementById("search-results");
    if (!container) return;

    state.searchResults = runSearchQuery(query);
    state.selectedSearchIdx = 0;

    if (!state.searchResults.length) {
      container.innerHTML = `<div class="search-empty">未找到与 "<strong>${escapeHtml(query)}</strong>" 匹配的章节或术语，请尝试搜索如 <code>Roofline</code>、<code>HCCL</code>、<code>ACLGraph</code>、<code>GRPO</code>、<code>T04</code>、<code>S09</code> 等关键词。</div>`;
      return;
    }

    container.innerHTML = state.searchResults
      .map((item, idx) => {
        const anchorSlug = item.heading && item.heading.slug ? `?h=${encodeURIComponent(item.heading.slug)}` : "";
        const href = `#/${item.doc.path}${anchorSlug}`;
        const titleHtml =
          item.titleHtml ||
          escapeHtml(`${item.doc.code && item.doc.code !== "HOME" ? item.doc.code + " · " : ""}${item.doc.title}`);
        return (
          `<a class="search-result-item ${idx === 0 ? "selected" : ""}" href="${href}" data-search-idx="${idx}">` +
          `<div class="search-result-top">` +
          `<span class="search-result-title">${titleHtml}</span>` +
          `<span class="search-result-part">${escapeHtml(item.doc.part || "")}</span>` +
          `</div>` +
          `<div class="search-result-excerpt">${item.snippet}</div>` +
          `</a>`
        );
      })
      .join("");
  }

  async function openSearchModal() {
    const modal = document.getElementById("search-modal");
    const input = document.getElementById("search-input");
    if (!modal || !input) return;
    modal.showModal();
    await ensureSearchIndexLoaded();
    renderSearchResults(input.value);
    requestAnimationFrame(() => input.focus());
  }

  function closeSearchModal() {
    const modal = document.getElementById("search-modal");
    modal?.close();
  }

  function updateSearchSelection(delta) {
    if (!state.searchResults.length) return;
    state.selectedSearchIdx =
      (state.selectedSearchIdx + delta + state.searchResults.length) % state.searchResults.length;
    const items = document.querySelectorAll(".search-result-item");
    items.forEach((el, idx) => {
      const sel = idx === state.selectedSearchIdx;
      el.classList.toggle("selected", sel);
      if (sel) el.scrollIntoView({ block: "nearest" });
    });
  }

  /* ------------------------------------------------------------------------
     10. SVG Zoom Lightbox Modal (Pan + Wheel Zoom + Controls)
     ------------------------------------------------------------------------ */

  function setupHardware() {
    let trigger = document.getElementById("hardware-btn");
    if (!trigger) {
      trigger = document.createElement("button");
      trigger.type = "button";
      trigger.className = "hardware-btn";
      trigger.setAttribute("aria-haspopup", "dialog");
      trigger.setAttribute("aria-label", "硬件速查");
      trigger.innerHTML = `${icon("chip")}<span>硬件速查</span>`;
      document.querySelector(".md-header__inner")?.append(trigger);
    }
    const panel = document.createElement("dialog");
    panel.className = "at-hardware";
    panel.setAttribute("aria-labelledby", "hardware-title");
    panel.innerHTML = `
      <div class="hardware-head"><h2 id="hardware-title">${icon("chip")}硬件速查</h2>
        <button class="icon-btn" aria-label="关闭" autofocus>${icon("close")}</button>
      </div>
      <div class="hardware-body">
        <p>第 0.1 章 · 单卡建模参数与 HCCL 拓扑示例</p>
        <table>
          <thead><tr><th scope="col">指标</th><th scope="col">Ascend 910B2</th><th scope="col">Ascend 950DT</th></tr></thead>
          <tbody>
            <tr><th scope="row">AIC / AIV</th><td>24C48V</td><td>32C64V</td></tr>
            <tr><th scope="row">Cube · BF16</th><td>320 TFLOPS</td><td>432 TFLOPS</td></tr>
            <tr><th scope="row">Vector · FP32</th><td>24 TFLOPS</td><td>48 TFLOPS</td></tr>
            <tr><th scope="row">HBM 容量</th><td>64 GiB</td><td>144 GiB</td></tr>
            <tr><th scope="row">HBM 带宽</th><td>1.6 TB/s</td><td>3.2 TB/s</td></tr>
            <tr><th scope="row">Ridge Point · BF16</th><td>200 FLOP/B</td><td>135 FLOP/B</td></tr>
            <tr><th scope="row">HCCL 平面 0</th><td>HCCS<br>100 GB/s 先验</td><td>nD-FullMesh<br>360 GB/s 单向链路</td></tr>
            <tr><th scope="row">HCCL 平面 1</th><td>RoCEv2<br>25 GB/s 线速</td><td>Multi-NetLayer Clos<br>400 GB/s 叶层上行</td></tr>
          </tbody>
        </table>
        <p><strong>如何读拐点</strong>　用 Cube 峰值除以 HBM 带宽。算术强度低于拐点时，先排查访存开销。</p>
        <p>950DT 的容量与互联取自训练拓扑 <code>a5_64_clos</code>。表中带宽按算子模型估算，若改用该拓扑的 4.0 TB/s，拐点为 108 FLOP/B。各平面带宽不能相加，实测耗时见 6.1。</p>
      </div>`;
    document.body.append(panel);
    trigger.addEventListener("click", () => panel.showModal());
    panel.querySelector("button").addEventListener("click", () => panel.close());
    panel.addEventListener("click", (e) => { if (e.target === panel) panel.close(); });
  }

  function setupZoom() {
    const dialog = document.createElement("dialog");
    dialog.className = "zoom-overlay";
    dialog.id = "zoom-overlay";
    dialog.setAttribute("aria-label", "图表缩放");
    dialog.innerHTML = `
      <div class="zoom-topbar">
        <span>滚轮缩放 · 拖动平移 · Esc 关闭</span>
        <div class="zoom-controls">
          <button aria-label="缩小" title="缩小">${icon("minus")}</button>
          <output id="zoom-scale-label">100%</output>
          <button aria-label="放大" title="放大">${icon("plus")}</button>
          <button aria-label="适应窗口" title="适应窗口">${icon("expand")}</button>
          <button aria-label="关闭" title="关闭" autofocus>${icon("close")}</button>
        </div>
      </div>
      <div class="zoom-viewport"><div class="zoom-canvas"></div></div>`;
    document.body.append(dialog);
    const view = dialog.querySelector(".zoom-viewport");
    const canvas = view.firstElementChild;
    const label = dialog.querySelector("output");
    let scale, tx, ty, drag, source;
    function paint() {
      canvas.style.transform = `translate3d(${tx}px,${ty}px,0) scale(${scale})`;
      label.textContent = `${Math.round(scale * 100)}%`;
    }
    function reset() {
      scale = 1;
      tx = ty = 0;
      paint();
    }
    function zoom(factor, x = 0, y = 0) {
      const next = Math.min(8, Math.max(0.4, scale * factor));
      tx = x - (x - tx) * next / scale;
      ty = y - (y - ty) * next / scale;
      scale = next;
      paint();
    }
    function open(el) {
      if (!el || dialog.open) return;
      source = el;
      // Move inline diagrams to preserve their IDs, CSS and marker references.
      if (el.tagName.toLowerCase() === "svg") {
        el.parentElement.style.minHeight = `${el.parentElement.offsetHeight}px`;
        el.parentElement.classList.add("at-zoom-source");
        canvas.append(el);
      } else {
        const image = new Image();
        image.alt = el.alt;
        image.src = el.src;
        canvas.append(image);
      }
      reset();
      dialog.showModal();
    }
    dialog.addEventListener("close", () => {
      const stage = document.querySelector(".at-zoom-source");
      if (stage) {
        if (!stage.childElementCount) stage.append(source);
        stage.style.removeProperty("min-height");
        stage.classList.remove("at-zoom-source");
      }
      canvas.replaceChildren();
      source = drag = null;
    });
    const [minus, plus, fit, close] = dialog.querySelectorAll("button");
    minus.onclick = () => zoom(0.8);
    plus.onclick = () => zoom(1.25);
    fit.onclick = reset;
    close.onclick = () => dialog.close();
    dialog.addEventListener("keydown", (e) => {
      if (e.key === "+" || e.key === "=") zoom(1.25);
      if (e.key === "-") zoom(0.8);
      if (e.key === "0") reset();
    });
    view.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = view.getBoundingClientRect();
      zoom(Math.exp(-Math.sign(e.deltaY) * 0.12), e.clientX - rect.left - rect.width / 2, e.clientY - rect.top - rect.height / 2);
    }, { passive: false });
    view.addEventListener("pointerdown", (e) => {
      if (!e.isPrimary || e.button !== 0) return;
      view.setPointerCapture(e.pointerId);
      drag = { x: e.clientX - tx, y: e.clientY - ty, background: e.target === view };
    });
    view.addEventListener("pointermove", (e) => {
      if (!drag || !e.isPrimary) return;
      tx = e.clientX - drag.x;
      ty = e.clientY - drag.y;
      drag.background = false;
      paint();
    });
    view.addEventListener("pointerup", () => { if (drag?.background) dialog.close(); });
    view.addEventListener("lostpointercapture", () => { drag = null; });
    document.addEventListener("click", (e) => {
      const card = e.target.closest(".mermaid-stage, [data-zoom-mermaid]")?.closest(".mermaid-card");
      const el = card ? card.querySelector(".mermaid-stage svg") : e.target.closest("img.at-figure");
      if (el) open(el);
    });
    document.addEventListener("keydown", (e) => {
      if (e.target.matches("img.at-figure") && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        open(e.target);
      }
    });
  }

  /* ------------------------------------------------------------------------
     11. Mobile Drawer & Event Listeners
     ------------------------------------------------------------------------ */
  function toggleMobileSidebar() {
    const sb = document.getElementById("sidebar");
    const bd = document.getElementById("sidebar-backdrop");
    if (sb && bd) {
      const open = !sb.classList.contains("open");
      document.getElementById("mobile-menu-btn").setAttribute("aria-expanded", String(open));
      sb.classList.toggle("open", open);
      bd.classList.toggle("open", open);
    }
  }

  function closeMobileSidebar() {
    const sb = document.getElementById("sidebar");
    const bd = document.getElementById("sidebar-backdrop");
    document.getElementById("mobile-menu-btn").setAttribute("aria-expanded", "false");
    if (sb) sb.classList.remove("open");
    if (bd) bd.classList.remove("open");
  }

  function updateReadingProgress() {
    const bar = document.getElementById("reading-progress");
    if (!bar) return;
    const docEl = document.documentElement;
    const maxScroll = docEl.scrollHeight - docEl.clientHeight;
    const pct = maxScroll > 0 ? Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100)) : 0;
    bar.style.width = `${pct.toFixed(1)}%`;
  }

  function bindGlobalEvents() {
    document.querySelector(".skip").addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById("markdown-root").focus();
    });
    // Theme toggle
    const themeBtn = document.getElementById("theme-toggle-btn");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "light";
        applyTheme(cur === "dark" ? "light" : "dark", true);
      });
    }

    // Mobile drawer
    const menuBtn = document.getElementById("mobile-menu-btn");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (menuBtn) menuBtn.addEventListener("click", toggleMobileSidebar);
    if (backdrop) backdrop.addEventListener("click", closeMobileSidebar);

    // Search trigger
    const searchBtn = document.getElementById("search-trigger-btn");
    if (searchBtn) searchBtn.addEventListener("click", openSearchModal);

    const searchModal = document.getElementById("search-modal");
    document.getElementById("search-close").onclick = closeSearchModal;
    if (searchModal) {
      searchModal.addEventListener("click", (e) => {
        if (e.target === searchModal) closeSearchModal();
        const item = e.target.closest(".search-result-item");
        if (item) {
          closeSearchModal();
        }
      });
    }

    const searchInput = document.getElementById("search-input");
    if (searchInput) {
      searchInput.addEventListener("input", () => renderSearchResults(searchInput.value));
      searchInput.addEventListener("keydown", (e) => {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          updateSearchSelection(1);
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          updateSearchSelection(-1);
        } else if (e.key === "Enter") {
          const items = document.querySelectorAll(".search-result-item");
          const chosen = items[state.selectedSearchIdx];
          if (chosen) {
            e.preventDefault();
            const href = chosen.getAttribute("href");
            closeSearchModal();
            if (href) window.location.hash = href.replace(/^#/, "");
          }
        }
      });
    }

    // Keyboard shortcuts: Cmd/Ctrl + K and Escape
    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        const modal = document.getElementById("search-modal");
        if (document.querySelector("dialog[open]:not(#search-modal)")) return;
        if (modal?.open) closeSearchModal();
        else openSearchModal();
      } else if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
        closeMobileSidebar();
      }
    });

    // Delegated clicks: sidebar collapse, code copy and anchor jump
    document.addEventListener("click", async (e) => {
      if (e.target.closest("#sidebar-nav a")) closeMobileSidebar();

      // 1. Sidebar group expand/collapse
      const togglePartBtn = e.target.closest("[data-toggle-part]");
      if (togglePartBtn) {
        const partId = togglePartBtn.getAttribute("data-toggle-part");
        const groupEl = togglePartBtn.closest(".nav-group");
        if (partId && groupEl) {
          const nowCollapsed = !groupEl.classList.contains("collapsed");
          groupEl.classList.toggle("collapsed", nowCollapsed);
          togglePartBtn.setAttribute("aria-expanded", String(!nowCollapsed));
          if (nowCollapsed) state.collapsedParts.add(partId);
          else state.collapsedParts.delete(partId);
          saveCollapsedState();
        }
        return;
      }

      // 1b. Level-2 Chapter subtree expand/collapse (3-level left sidebar)
      const toggleChBtn = e.target.closest("[data-toggle-chapter]");
      if (toggleChBtn) {
        const chPath = toggleChBtn.getAttribute("data-toggle-chapter");
        const chEl = toggleChBtn.closest(".nav-chapter-item");
        if (chPath && chEl) {
          const nowCollapsed = !chEl.classList.contains("ch-collapsed");
          chEl.classList.toggle("ch-collapsed", nowCollapsed);
          toggleChBtn.setAttribute("aria-expanded", String(!nowCollapsed));
          if (nowCollapsed) state.expandedChapters.delete(chPath);
          else state.expandedChapters.add(chPath);
        }
        return;
      }

      // 2. Copy code button
      const copyBtn = e.target.closest(".copy-code-btn");
      if (copyBtn) {
        const raw = decodeURIComponent(copyBtn.getAttribute("data-raw-code") || "");
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(raw);
          } else {
            const ta = document.createElement("textarea");
            ta.value = raw;
            document.body.appendChild(ta);
            ta.select();
            try {
              if (!document.execCommand("copy")) throw new Error();
            } finally { ta.remove(); }
          }
          copyBtn.innerHTML = `${icon("check")}已复制`;
          copyBtn.classList.add("copied");
        } catch (_) {
          copyBtn.innerHTML = `${icon("warning")}请手动复制`;
        }
        clearTimeout(copyBtn.resetTimer);
        copyBtn.resetTimer = setTimeout(() => {
          copyBtn.innerHTML = `${icon("copy")}复制`;
          copyBtn.classList.remove("copied");
        }, 1800);
        return;
      }

      // 3. Same-page anchor scroll
      const anchorLink = e.target.closest("[data-anchor-jump]");
      if (anchorLink) {
        const anchorId = anchorLink.getAttribute("data-anchor-jump");
        if (anchorId) {
          e.preventDefault();
          history.replaceState(null, "", `#/${state.currentPath}?h=${encodeURIComponent(anchorId)}`);
          scrollToHeading(anchorId);
        }
      }
    });

    // Hash routing & scroll progress
    window.addEventListener("hashchange", loadRoute);
    window.addEventListener("scroll", updateReadingProgress, { passive: true });
  }

  /* ------------------------------------------------------------------------
     12. Bootstrap
     ------------------------------------------------------------------------ */

  function initMaterial() {
    // Keep Material's navigation, search and code controls. Share article enhancements.
    const syncTheme = () => {
      const dark = document.body.dataset.mdColorScheme === "slate";
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      renderMermaidDiagrams();
    };
    new MutationObserver(syncTheme).observe(document.body, {
      attributes: true, attributeFilter: ["data-md-color-scheme"]
    });
    const update = () => {
      const article = document.querySelector("article.md-typeset");
      if (!article) return;
      article.querySelectorAll("pre.at-mermaid").forEach((pre) => {
        pre.outerHTML = renderCodeCard(pre.textContent, "mermaid");
      });
      article.querySelectorAll("blockquote > p:first-child").forEach((p) => {
        const match = p.innerHTML.match(/^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION|DANGER)\]([^\n]*)(?:\n|$)/i);
        if (!match) return;
        const meta = CALLOUT_META[match[1].toUpperCase()];
        const block = p.parentElement;
        block.classList.add("callout", meta.cls);
        p.innerHTML = p.innerHTML.slice(match[0].length);
        block.insertAdjacentHTML("afterbegin", `<div class="callout-title">${meta.icon}<span>${match[2].trim() || meta.label}</span></div>`);
        if (!p.textContent.trim()) p.remove();
      });
      if (window.renderMathInElement) {
        article.querySelectorAll(".arithmatex").forEach((node) => window.renderMathInElement(node, {throwOnError: false}));
      }
      enhanceArticle(article);
      syncTheme();
    };
    if (typeof document$ !== "undefined") document$.subscribe(update);
    else update();
  }

  async function prefetchSidebarHeadings() {
    try {
      const resp = await fetch("assets/search-index.json", { cache: "no-cache" });
      if (!resp.ok) return;
      const payload = await resp.json();
      let changed = false;
      for (const doc of payload.documents || []) {
        if (doc && doc.path && Array.isArray(doc.headings) && doc.headings.length && !state.chapterHeadings.has(doc.path)) {
          state.chapterHeadings.set(doc.path, doc.headings.filter((h) => h.level === 2 || h.level === 3));
          changed = true;
        }
      }
      if (changed) renderSidebar();
    } catch (_) {}
  }

  function init() {
    setupHardware();
    setupZoom();
    if (!document.getElementById("markdown-root")) {
      initMaterial();
      return;
    }
    if (!/Mac|iPhone|iPad/.test(navigator.platform)) {
      document.querySelector(".search-trigger .kbd-shortcut").textContent = "Ctrl K";
    }
    loadCollapsedState();
    applyTheme(getInitialTheme(), false);
    bindGlobalEvents();
    loadRoute();
    prefetchSidebarHeadings();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
