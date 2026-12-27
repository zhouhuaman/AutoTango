"""Multi-plane nD-FullMesh and Clos topology parsing, validation, and on-demand routing."""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .contracts import Issue, Plane, Topology, decode, loads

MAX_TOPOLOGY_BYTES = 262_144
MAX_TOPOLOGY_DEPTH = 8
_PLANE_FIELDS = frozenset({
    "netlayer",
    "kind",
    "dims",
    "group_size",
    "alpha_ns",
    "bytes_s",
    "sharing",
    "disabled_pairs",
})
_TOPOLOGY_FIELDS = frozenset({
    "schema",
    "topology_id",
    "arch",
    "world_size",
    "hbm_bytes",
    "peak_flops_s",
    "hbm_bytes_s",
    "planes",
})
_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BANNED_YAML_TOKEN_RE = re.compile(r"(?:^|\s)(?:&|\*|![^\s]|<<\s*:)|^\s*(?:---|\.\.\.)\s*$")


class UnreachableRouteError(ValueError):
    """Raised when no enabled path connects src to dst across allowed netlayers."""


def _check_depth(obj: Any, depth: int = 0) -> None:
    if depth > MAX_TOPOLOGY_DEPTH:
        raise ValueError("topology nesting depth exceeded")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_depth(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_depth(item, depth + 1)


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_int_array(text: str, depth: int = 1) -> List[Any]:
    if depth > MAX_TOPOLOGY_DEPTH:
        raise ValueError("array nesting depth exceeded")
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        raise ValueError("expected bracketed integer array")
    inner = s[1:-1].strip()
    if not inner:
        return []
    items: List[Any] = []
    bracket_level = 0
    token_chars: List[str] = []
    for ch in inner:
        if ch == "[":
            bracket_level += 1
            token_chars.append(ch)
        elif ch == "]":
            bracket_level -= 1
            if bracket_level < 0:
                raise ValueError("unbalanced brackets in YAML array")
            token_chars.append(ch)
        elif ch == "," and bracket_level == 0:
            part = "".join(token_chars).strip()
            if not part:
                raise ValueError("empty element in YAML array")
            items.append(_parse_array_elem(part, depth))
            token_chars = []
        else:
            token_chars.append(ch)
    if bracket_level != 0:
        raise ValueError("unbalanced brackets in YAML array")
    tail = "".join(token_chars).strip()
    if not tail:
        raise ValueError("trailing comma in YAML array")
    items.append(_parse_array_elem(tail, depth))
    return items


def _parse_array_elem(part: str, depth: int) -> Any:
    if part.startswith("["):
        return _parse_int_array(part, depth + 1)
    if not _INT_RE.fullmatch(part):
        raise ValueError("YAML inline arrays only accept integers")
    return int(part)


def _parse_yaml_scalar(raw_val: str) -> Any:
    val = raw_val.strip()
    if not val:
        raise ValueError("missing scalar value")
    if any(ch in val for ch in ("{", "}", "|", ">")):
        raise ValueError("unsupported YAML flow or block construct")
    if val.startswith(("[",)):
        return _parse_int_array(val, depth=2)
    if val.startswith(("&", "*", "!")):
        raise ValueError("YAML anchors, aliases, and tags are forbidden")
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        if len(val) < 2:
            raise ValueError("malformed quoted string")
        inner = val[1:-1]
        if "\\" in inner or val[0] in inner:
            raise ValueError("escape sequences in restricted YAML strings are forbidden")
        return inner
    if val == "true":
        return True
    if val == "false":
        return False
    if val == "null":
        return None
    if _INT_RE.fullmatch(val):
        return int(val)
    if re.fullmatch(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$", val):
        num = float(val)
        if not math.isfinite(num):
            raise ValueError("non-finite float in YAML")
        return num
    if not re.fullmatch(r"^[a-zA-Z0-9_.-]+$", val):
        raise ValueError("invalid unquoted YAML scalar")
    return val


def parse_restricted_yaml(text: str) -> Dict[str, Any]:
    """Parse the restricted indentation-based YAML subset defined in Architecture §6.1."""
    if len(text.encode("utf-8")) > MAX_TOPOLOGY_BYTES:
        raise ValueError("topology document exceeds maximum size")
    for ch in text:
        code = ord(ch)
        if ch == "\t" or (code < 32 and ch not in ("\n", "\r")) or code == 127:
            raise ValueError("forbidden control character or tab in YAML")

    lines: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        if _BANNED_YAML_TOKEN_RE.search(raw_line):
            raise ValueError("forbidden YAML anchor, alias, tag, merge, or document marker")
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    if not lines:
        raise ValueError("empty YAML document")
    if lines[0][0] != 0:
        raise ValueError("top-level YAML must have zero indentation")

    def parse_block(idx: int, expected_indent: int, depth: int) -> Tuple[Any, int]:
        if depth > MAX_TOPOLOGY_DEPTH:
            raise ValueError("YAML nesting depth exceeded")
        if idx >= len(lines):
            raise ValueError("unexpected end of YAML block")
        first_indent, first_content = lines[idx]
        if first_indent != expected_indent:
            raise ValueError("inconsistent YAML indentation")
        if first_content == "-" or first_content.startswith("- "):
            return parse_list(idx, expected_indent, depth)
        return parse_mapping(idx, expected_indent, depth)

    def parse_mapping(idx: int, base_indent: int, depth: int) -> Tuple[Dict[str, Any], int]:
        mapping: Dict[str, Any] = {}
        while idx < len(lines):
            indent, content = lines[idx]
            if indent < base_indent:
                break
            if indent > base_indent:
                raise ValueError("unexpected indentation in YAML mapping")
            if content == "-" or content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError("expected key: value in YAML mapping")
            key_raw, rest_raw = content.split(":", 1)
            key = key_raw.strip()
            if key == "<<" or not _KEY_RE.fullmatch(key):
                raise ValueError("invalid or forbidden YAML mapping key")
            if key in mapping:
                raise ValueError(f"duplicate YAML key: {key}")
            rest = rest_raw.strip()
            idx += 1
            if rest:
                mapping[key] = _parse_yaml_scalar(rest)
            else:
                if idx >= len(lines) or lines[idx][0] <= base_indent:
                    raise ValueError(f"empty nested block for key: {key}")
                child_indent = lines[idx][0]
                val, idx = parse_block(idx, child_indent, depth + 1)
                mapping[key] = val
        return mapping, idx

    def parse_list(idx: int, base_indent: int, depth: int) -> Tuple[List[Any], int]:
        items: List[Any] = []
        while idx < len(lines):
            indent, content = lines[idx]
            if indent < base_indent:
                break
            if indent != base_indent:
                raise ValueError("unexpected indentation in YAML list")
            if not (content == "-" or content.startswith("- ")):
                raise ValueError("expected list item starting with '-'")
            item_rest = content[1:].strip()
            idx += 1
            if not item_rest:
                if idx >= len(lines) or lines[idx][0] <= base_indent:
                    raise ValueError("empty YAML list item")
                val, idx = parse_block(idx, lines[idx][0], depth + 1)
                items.append(val)
            elif ":" in item_rest and not item_rest.startswith("["):
                k_raw, v_raw = item_rest.split(":", 1)
                k = k_raw.strip()
                if k == "<<" or not _KEY_RE.fullmatch(k):
                    raise ValueError("invalid YAML object list key")
                v_str = v_raw.strip()
                obj: Dict[str, Any] = {}
                item_indent = base_indent + 2
                if v_str:
                    obj[k] = _parse_yaml_scalar(v_str)
                else:
                    if idx >= len(lines) or lines[idx][0] <= base_indent:
                        raise ValueError("empty nested value in YAML object list")
                    nested_val, idx = parse_block(idx, lines[idx][0], depth + 2)
                    obj[k] = nested_val
                if idx < len(lines) and lines[idx][0] > base_indent:
                    sibling_indent = lines[idx][0]
                    if sibling_indent < item_indent:
                        raise ValueError("misaligned YAML object list fields")
                    extra_map, idx = parse_mapping(idx, sibling_indent, depth + 1)
                    for ek, ev in extra_map.items():
                        if ek in obj:
                            raise ValueError(f"duplicate YAML key: {ek}")
                        obj[ek] = ev
                items.append(obj)
            else:
                items.append(_parse_yaml_scalar(item_rest))
        return items, idx

    result, next_idx = parse_mapping(0, 0, 1)
    if next_idx != len(lines):
        raise ValueError("trailing unparsed content in YAML document")
    return result


def _normalize_topology_dict(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("topology root must be an object")
    _check_depth(raw)
    if set(raw.keys()) != _TOPOLOGY_FIELDS:
        raise ValueError("invalid fields in Topology")
    planes_raw = raw.get("planes")
    if not isinstance(planes_raw, list):
        raise ValueError("planes must be a list")
    norm_planes: List[Dict[str, Any]] = []
    for plane in planes_raw:
        if not isinstance(plane, dict):
            raise ValueError("each plane must be an object")
        extra = set(plane.keys()) - _PLANE_FIELDS
        required = _PLANE_FIELDS - {"disabled_pairs"}
        if extra or not required.issubset(plane.keys()):
            raise ValueError("invalid fields in Plane")
        copied = dict(plane)
        copied.setdefault("disabled_pairs", [])
        norm_planes.append(copied)
    out = dict(raw)
    out["planes"] = norm_planes
    return out


def parse_topology_text(text: str) -> Topology:
    """Parse JSON (preferred) or restricted YAML text into a validated Topology record."""
    if len(text.encode("utf-8")) > MAX_TOPOLOGY_BYTES:
        raise ValueError("topology content exceeds maximum byte limit")
    stripped = text.lstrip()
    if not stripped:
        raise ValueError("empty topology input")
    if stripped[0] in ("{", "["):
        raw = loads(text)
    else:
        raw = parse_restricted_yaml(text)
    norm = _normalize_topology_dict(raw)
    topo = decode(Topology, norm)
    issues = validate_topology(topo)
    if issues:
        codes = ",".join(i.rule for i in issues)
        raise ValueError(f"invalid topology ({codes})")
    return topo


def load_topology(source: Path) -> Topology:
    """Load and validate a Topology from a JSON or restricted YAML file path."""
    path = Path(source)
    if path.is_symlink():
        raise ValueError("symlink topology paths are rejected")
    if not path.is_file():
        raise FileNotFoundError(f"topology file not found: {path.name}")
    if path.stat().st_size > MAX_TOPOLOGY_BYTES:
        raise ValueError("topology file exceeds maximum allowed size")
    text = path.read_text(encoding="utf-8")
    return parse_topology_text(text)


def validate_topology(topo: Topology) -> List[Issue]:
    """Validate structural, arithmetic, and link invariants of a Topology instance."""
    issues: List[Issue] = []
    tid = topo.topology_id if isinstance(topo.topology_id, str) and topo.topology_id else "unknown"
    if topo.schema != "autotango.topology.v1":
        issues.append(Issue("CAPABILITY", "comm", "topology_schema", (tid,), (), None))
    if topo.world_size <= 0:
        issues.append(Issue("WORLD_SIZE", "comm", "topology_world_size", (tid,), (), None))
    if topo.hbm_bytes <= 0 or topo.peak_flops_s <= 0 or topo.hbm_bytes_s <= 0:
        issues.append(Issue("CAPABILITY", "comm", "topology_device_limits", (tid,), (), None))
    if not topo.planes:
        issues.append(Issue("CAPABILITY", "comm", "topology_empty_planes", (tid,), (), None))
        return issues

    seen_netlayers = set()
    for plane in topo.planes:
        pref = (tid, f"netlayer.{plane.netlayer}")
        if plane.netlayer < 0 or plane.netlayer in seen_netlayers:
            issues.append(Issue("CAPABILITY", "comm", "unique_netlayer", pref, (), None))
        seen_netlayers.add(plane.netlayer)

        if plane.group_size <= 0 or (topo.world_size > 0 and topo.world_size % plane.group_size != 0):
            issues.append(Issue("WORLD_SIZE", "comm", "plane_group_size", pref, (), None))

        if plane.bytes_s <= 0 or plane.alpha_ns < 0:
            issues.append(Issue("CAPABILITY", "comm", "plane_bandwidth", pref, (), None))

        if plane.kind == "nd_fullmesh":
            if not plane.dims or any(d <= 0 for d in plane.dims):
                issues.append(Issue("CAPABILITY", "comm", "mesh_dims", pref, (), None))
            else:
                prod = 1
                for d in plane.dims:
                    prod *= d
                if prod != plane.group_size:
                    issues.append(Issue("CAPABILITY", "comm", "mesh_dims_product", pref, (), None))
        elif plane.kind == "clos":
            if (
                len(plane.dims) != 2
                or plane.dims[0] <= 0
                or plane.dims[1] <= 0
                or plane.group_size <= 0
                or plane.group_size % plane.dims[0] != 0
            ):
                issues.append(Issue("CAPABILITY", "comm", "clos_dims", pref, (), None))
        else:
            issues.append(Issue("CAPABILITY", "comm", "plane_kind", pref, (), None))

        for pair in plane.disabled_pairs:
            if (
                len(pair) != 2
                or pair[0] < 0
                or pair[1] < 0
                or pair[0] >= topo.world_size
                or pair[1] >= topo.world_size
                or pair[0] == pair[1]
            ):
                bad_ranks = tuple(r for r in pair if isinstance(r, int) and 0 <= r < max(1, topo.world_size))
                issues.append(Issue("CAPABILITY", "comm", "disabled_pairs", pref, bad_ranks, None))
                break

    return issues


@lru_cache(maxsize=64)
def _disabled_lookup(disabled_pairs: Tuple[Tuple[int, ...], ...]) -> frozenset:
    return frozenset((p[0], p[1]) for p in disabled_pairs if len(p) == 2)


def _to_mixed_radix(local_idx: int, dims: Tuple[int, ...]) -> List[int]:
    coords = [0] * len(dims)
    rem = local_idx
    for i in range(len(dims) - 1, -1, -1):
        d = dims[i]
        coords[i] = rem % d
        rem //= d
    return coords


def _from_mixed_radix(coords: Sequence[int], dims: Tuple[int, ...]) -> int:
    idx = 0
    for c, d in zip(coords, dims):
        idx = idx * d + c
    return idx


def _route_on_plane(
    plane: Plane,
    src: int,
    dst: int,
    slot_src: int,
    slot_dst: int,
    flow: int,
    slot_to_rank: Optional[Sequence[int]],
) -> Optional[Tuple[str, ...]]:
    block_u = slot_src // plane.group_size
    block_v = slot_dst // plane.group_size
    if block_u != block_v:
        return None
    disabled = _disabled_lookup(plane.disabled_pairs)
    if (src, dst) in disabled:
        return None

    local_u = slot_src % plane.group_size
    local_v = slot_dst % plane.group_size
    nl = plane.netlayer

    if plane.kind == "nd_fullmesh":
        cur = _to_mixed_radix(local_u, plane.dims)
        target = _to_mixed_radix(local_v, plane.dims)
        hops: List[str] = []
        base = block_u * plane.group_size
        for dim_idx in range(len(plane.dims)):
            if cur[dim_idx] == target[dim_idx]:
                continue
            prev_slot = base + _from_mixed_radix(cur, plane.dims)
            cur[dim_idx] = target[dim_idx]
            next_slot = base + _from_mixed_radix(cur, plane.dims)
            r_u = slot_to_rank[prev_slot] if slot_to_rank is not None else prev_slot
            r_v = slot_to_rank[next_slot] if slot_to_rank is not None else next_slot
            if (r_u, r_v) in disabled:
                return None
            hops.append(f"nl{nl}:link:{r_u}->{r_v}")
        return tuple(hops)

    if plane.kind == "clos":
        num_leaves, num_spines = plane.dims
        ports_per_leaf = plane.group_size // num_leaves
        leaf_u = local_u // ports_per_leaf
        leaf_v = local_v // ports_per_leaf
        if leaf_u == leaf_v:
            return (f"nl{nl}:ep_tx:{src}", f"nl{nl}:ep_rx:{dst}")
        spine = (flow if flow >= 0 else -flow) % num_spines
        if plane.sharing == "leaf_uplink":
            return (
                f"nl{nl}:ep_tx:{src}",
                f"nl{nl}:up:b{block_u}:l{leaf_u}->s{spine}",
                f"nl{nl}:down:b{block_u}:s{spine}->l{leaf_v}",
                f"nl{nl}:ep_rx:{dst}",
            )
        return (
            f"nl{nl}:ep_tx:{src}",
            f"nl{nl}:fabric:b{block_u}:l{leaf_u}->s{spine}->l{leaf_v}",
            f"nl{nl}:ep_rx:{dst}",
        )

    return None


@lru_cache(maxsize=32)
def _invert_rank_order(rank_order: Tuple[int, ...]) -> Optional[Dict[int, int]]:
    if all(r == idx for idx, r in enumerate(rank_order)):
        return None
    return {r: idx for idx, r in enumerate(rank_order)}


def reachable_planes(
    topo: Topology,
    src: int,
    dst: int,
    layers: Sequence[int],
    flow: int = 0,
    rank_order: Optional[Sequence[int]] = None,
) -> List[Tuple[Plane, Tuple[str, ...]]]:
    """Return all planes in `layers` that can carry `src -> dst`, ordered by locality and latency."""
    if not (0 <= src < topo.world_size and 0 <= dst < topo.world_size):
        raise ValueError("rank out of topology bounds")
    if not layers:
        raise UnreachableRouteError("no netlayers specified")

    plane_by_nl = {p.netlayer: p for p in topo.planes}
    allowed_planes: List[Plane] = []
    seen = set()
    for nl in layers:
        if nl not in plane_by_nl:
            raise UnreachableRouteError(f"unknown netlayer {nl}")
        if nl not in seen:
            seen.add(nl)
            allowed_planes.append(plane_by_nl[nl])

    if src == dst:
        best = min(allowed_planes, key=lambda p: (p.group_size, p.alpha_ns, -p.bytes_s))
        return [(best, ())]

    slot_src = src
    slot_dst = dst
    ro_tuple: Optional[Tuple[int, ...]] = None
    if rank_order is not None:
        if len(rank_order) != topo.world_size:
            raise ValueError("rank_order length mismatch")
        ro_tuple = rank_order if isinstance(rank_order, tuple) else tuple(rank_order)
        inv = _invert_rank_order(ro_tuple)
        if inv is not None:
            if src not in inv or dst not in inv:
                raise ValueError("rank missing from rank_order")
            slot_src = inv[src]
            slot_dst = inv[dst]
        else:
            ro_tuple = None

    candidates: List[Tuple[Plane, Tuple[str, ...]]]= []
    for plane in allowed_planes:
        links = _route_on_plane(plane, src, dst, slot_src, slot_dst, flow, ro_tuple)
        if links is not None:
            candidates.append((plane, links))

    candidates.sort(key=lambda item: (item[0].group_size, len(item[1]), item[0].alpha_ns, -item[0].bytes_s))
    return candidates


def route(
    topo: Topology,
    src: int,
    dst: int,
    layers: Sequence[int],
    flow: int,
    rank_order: Optional[Sequence[int]] = None,
) -> Tuple[str, ...]:
    """Compute on-demand link path from `src` to `dst` without materializing an O(W^2) edge matrix."""
    if not (0 <= src < topo.world_size and 0 <= dst < topo.world_size):
        raise ValueError("rank out of topology bounds")
    if not layers:
        raise UnreachableRouteError("empty netlayer list")
    plane_by_nl = {p.netlayer: p for p in topo.planes}
    for nl in layers:
        if nl not in plane_by_nl:
            raise UnreachableRouteError(f"netlayer {nl} absent from topology")
    if src == dst:
        return ()

    candidates = reachable_planes(topo, src, dst, layers, flow=flow, rank_order=rank_order)
    if not candidates:
        raise UnreachableRouteError(f"no reachable path from rank {src} to {dst} on layers {tuple(layers)}")
    return candidates[0][1]


def link_bandwidth_map(topo: Topology) -> Dict[str, int]:
    """Lookup bandwidth (B/s) of a routed link identifier by its netlayer prefix."""
    return {f"nl{p.netlayer}:": p.bytes_s for p in topo.planes}


def link_capacity_bytes_s(topo: Topology, link_id: str) -> int:
    """Return physical byte/s capacity of any link identifier emitted by `route`."""
    prefix, sep, _ = link_id.partition(":")
    if not sep or not prefix.startswith("nl"):
        raise ValueError(f"invalid link identifier: {link_id}")
    nl = int(prefix[2:])
    for p in topo.planes:
        if p.netlayer == nl:
            return p.bytes_s
    raise ValueError(f"unknown netlayer in link identifier: {link_id}")


def builtin_topology(scenario: str) -> Topology:
    """Return built-in 950DT topology presets (16, 64 mesh/clos, 1024 clos/4D-ubmesh)."""
    hbm_b = 154_618_822_656
    flops_s = 432_000_000_000_000
    hbm_bw = 4_000_000_000_000
    presets: Dict[str, Topology] = {
        "a5_16": Topology(
            "autotango.topology.v1",
            "a5_16",
            "950DT",
            16,
            hbm_b,
            flops_s,
            hbm_bw,
            (
                Plane(0, "nd_fullmesh", (8,), 8, 500, 360_000_000_000, "directed_link", ()),
                Plane(1, "clos", (2, 2), 16, 1800, 400_000_000_000, "leaf_uplink", ()),
            ),
        ),
        "a5_64": Topology(
            "autotango.topology.v1",
            "a5_64",
            "950DT",
            64,
            hbm_b,
            flops_s,
            hbm_bw,
            (
                Plane(0, "nd_fullmesh", (8,), 8, 500, 360_000_000_000, "directed_link", ()),
                Plane(1, "nd_fullmesh", (8, 8), 64, 1200, 400_000_000_000, "directed_link", ()),
            ),
        ),
        "a5_64_single_mesh": Topology(
            "autotango.topology.v1",
            "a5_64_single_mesh",
            "950DT",
            64,
            hbm_b,
            flops_s,
            hbm_bw,
            (Plane(0, "nd_fullmesh", (8, 8), 64, 900, 760_000_000_000, "directed_link", ()),),
        ),
        "a5_64_clos": Topology(
            "autotango.topology.v1",
            "a5_64_clos",
            "950DT",
            64,
            hbm_b,
            flops_s,
            hbm_bw,
            (
                Plane(0, "nd_fullmesh", (8,), 8, 500, 360_000_000_000, "directed_link", ()),
                Plane(1, "clos", (8, 4), 64, 2000, 400_000_000_000, "leaf_uplink", ()),
            ),
        ),
        "a5_1024": Topology(
            "autotango.topology.v1",
            "a5_1024",
            "950DT",
            1024,
            hbm_b,
            flops_s,
            hbm_bw,
            (
                Plane(0, "nd_fullmesh", (8, 8), 64, 600, 360_000_000_000, "directed_link", ()),
                Plane(1, "clos", (16, 8), 1024, 2400, 400_000_000_000, "leaf_uplink", ()),
            ),
        ),
        "a5_1024_ubmesh": Topology(
            "autotango.topology.v1",
            "a5_1024_ubmesh",
            "950DT",
            1024,
            hbm_b,
            flops_s,
            hbm_bw,
            (
                Plane(0, "nd_fullmesh", (8,), 8, 500, 360_000_000_000, "directed_link", ()),
                Plane(1, "nd_fullmesh", (4, 4, 8, 8), 1024, 1800, 400_000_000_000, "directed_link", ()),
            ),
        ),
    }
    if scenario not in presets:
        raise KeyError(f"unknown builtin topology scenario: {scenario}")
    return presets[scenario]
