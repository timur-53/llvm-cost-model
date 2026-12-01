"""Extract features from the text of one LLVM IR function (or a module with one defined function)."""
import re
from collections import Counter

TERMINATORS = {"br", "ret", "switch", "unreachable", "invoke", "resume", "indirectbr"}
MODIFIERS = {"tail", "musttail", "notail"}
INT_ARITH = {"add", "sub", "mul", "udiv", "sdiv", "urem", "srem", "shl", "lshr", "ashr", "and", "or", "xor"}
FP_ARITH = {"fadd", "fsub", "fmul", "fdiv", "frem", "fneg"}
CASTS = {"trunc", "zext", "sext", "fptrunc", "fpext", "fptoui", "fptosi", "uitofp", "sitofp",
         "ptrtoint", "inttoptr", "bitcast", "addrspacecast"}
LABEL_REF = re.compile(r"label %([\w.\-$]+)")
LABEL_DEF = re.compile(r"^([\w.\-$]+):")
OPCODE = re.compile(r"^\s+(?:%[\w.\-$\"]+\s*=\s*)?(\w+)")

FEATURE_NAMES = [
    "n_inst", "n_blocks", "n_loads", "n_stores", "n_allocas", "n_calls", "n_phi", "n_gep",
    "n_int_arith", "n_fp_arith", "n_cmp", "n_casts", "n_select", "n_cond_br", "n_uncond_br",
    "n_backedges", "frac_mem", "frac_branch", "frac_alloca", "frac_call", "insts_per_block",
]


def function_body(text):
    """Return the lines inside the first 'define ... {' ... '}' of the text."""
    lines, inside, body = text.splitlines(), False, []
    for ln in lines:
        if not inside and ln.startswith("define "):
            inside = True
            continue
        if inside:
            if ln.startswith("}"):
                break
            body.append(ln)
    return body


def parse(text):
    """Return (opcode Counter, instruction count, blocks as ordered dict name->successors, cond_br count)."""
    ops, n_inst, cond_br = Counter(), 0, 0
    blocks, cur = {}, "ENTRY"
    blocks[cur] = []
    for ln in function_body(text):
        if not ln.strip() or ln.lstrip().startswith(";"):
            continue
        m = LABEL_DEF.match(ln)
        if m and not ln.startswith(" "):
            cur = m.group(1)
            blocks[cur] = []
            continue
        if not ln.startswith(" "):
            continue
        if ln.startswith("    "):
            # continuation line (e.g. switch cases); record jump targets but it is not an instruction
            blocks[cur].extend(LABEL_REF.findall(ln))
            continue
        om = OPCODE.match(ln)
        if not om:
            continue
        op = om.group(1)
        if op in MODIFIERS:
            rest = ln.split(op, 1)[1].split()
            op = rest[0] if rest else op
        ops[op] += 1
        n_inst += 1
        if op == "br" and "br i1" in ln:
            cond_br += 1
        if op in TERMINATORS:
            blocks[cur].extend(LABEL_REF.findall(ln))
    return ops, n_inst, blocks, cond_br


def count_backedges(blocks):
    """Back edges via iterative DFS from the entry block (approximates the number of loops)."""
    color, back = {}, 0
    stack = [("ENTRY", iter(blocks.get("ENTRY", [])))]
    color["ENTRY"] = 1
    while stack:
        node, it = stack[-1]
        for nxt in it:
            if nxt not in blocks:
                continue
            if color.get(nxt, 0) == 1:
                back += 1
            elif color.get(nxt, 0) == 0:
                color[nxt] = 1
                stack.append((nxt, iter(blocks[nxt])))
                break
        else:
            color[node] = 2
            stack.pop()
    return back


def extract(text):
    ops, n, blocks, cond = parse(text)
    if n == 0:
        return None
    nb = sum(ops[t] for t in TERMINATORS)
    mem = ops["load"] + ops["store"]
    f = {
        "n_inst": n, "n_blocks": nb, "n_loads": ops["load"], "n_stores": ops["store"],
        "n_allocas": ops["alloca"], "n_calls": ops["call"] + ops["invoke"], "n_phi": ops["phi"],
        "n_gep": ops["getelementptr"],
        "n_int_arith": sum(ops[o] for o in INT_ARITH), "n_fp_arith": sum(ops[o] for o in FP_ARITH),
        "n_cmp": ops["icmp"] + ops["fcmp"], "n_casts": sum(ops[o] for o in CASTS),
        "n_select": ops["select"], "n_cond_br": cond, "n_uncond_br": ops["br"] - cond,
        "n_backedges": count_backedges(blocks),
        "frac_mem": mem / n, "frac_branch": ops["br"] / n, "frac_alloca": ops["alloca"] / n,
        "frac_call": (ops["call"] + ops["invoke"]) / n, "insts_per_block": n / max(nb, 1),
    }
    return f


def instruction_count(text):
    return parse(text)[1]
