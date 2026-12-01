"""Insert blank lines around if/for/while blocks in C++/CUDA and Python sources.

Adjacent control statements that are both short (header + one body line) stay together,
so runs of guard clauses are not split apart.

Usage: python3 tools/space_blocks.py src/* tests/*.py
Then run clang-format and ruff format as usual; both keep the inserted blank lines.
"""

import ast
import re
import sys

CPP_CONTROL = re.compile(r"(if|for|while)\s*\(")


def indent(line):
    return len(line) - len(line.lstrip())


def cpp_spans(lines):
    """Return (start, end, short) for each control statement; start includes attached comments."""
    spans = []
    for i, line in enumerate(lines):
        s = line.lstrip()
        if not CPP_CONTROL.match(s):
            continue
        k = indent(line)
        end = i
        j = i + 1
        while j < len(lines):
            if not lines[j].strip():
                j += 1
                continue
            t = lines[j].lstrip()
            if indent(lines[j]) > k:
                end = j
            elif indent(lines[j]) == k and (t.startswith("}") or t.startswith("else")):
                end = j
                if t.startswith("}") and not re.match(r"}\s*(else|while)\b", t):
                    break
            else:
                break
            j += 1
        start = i
        while start > 0 and lines[start - 1].lstrip().startswith(("//", "#")):
            start -= 1
        spans.append((start, end, end - i <= 1))
    return spans


def cpp_blank_before(lines):
    spans = cpp_spans(lines)
    by_start = {sp[0]: sp for sp in spans}
    by_end = {sp[1]: sp for sp in spans}
    insert = set()  # blank line goes before this index
    for start, end, short in spans:
        k = indent(first_control(lines, start))
        # Before.
        if start > 0:
            prev = lines[start - 1]
            neighbour = by_end.get(start - 1)
            if (
                prev.strip()
                and indent(prev) >= k
                and not prev.rstrip().endswith("{")
                and not (neighbour and neighbour[2] and short)
            ):
                insert.add(start)
        # After.
        if end + 1 < len(lines):
            nxt = lines[end + 1]
            t = nxt.lstrip()
            neighbour = by_start.get(end + 1)
            if (
                nxt.strip()
                and indent(nxt) == k
                and not t.startswith("}")
                and not (neighbour and neighbour[2] and short)
            ):
                insert.add(end + 1)
    return insert


def first_control(lines, start):
    return next(x for x in lines[start:] if not x.lstrip().startswith(("//", "#")))


def py_blank_before(source, lines):
    insert = set()
    control = (ast.If, ast.For, ast.While, ast.AsyncFor)

    def short(node):
        return isinstance(node, control) and node.end_lineno - node.lineno <= 1

    for node in ast.walk(ast.parse(source)):
        for field in ("body", "orelse", "finalbody", "handlers"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for a, b in zip(body, body[1:]):
                if not (isinstance(a, control) or isinstance(b, control)):
                    continue
                if short(a) and short(b):
                    continue
                gap = lines[a.end_lineno : b.lineno - 1]  # 0-based lines between the two
                if any(not x.strip() for x in gap):
                    continue
                insert.add(a.end_lineno)  # 0-based index of the line after a
    return insert


def main():
    for path in sys.argv[1:]:
        text = open(path).read()
        lines = text.split("\n")
        insert = py_blank_before(text, lines) if path.endswith(".py") else cpp_blank_before(lines)
        out = []
        for i, line in enumerate(lines):
            if i in insert and out and out[-1].strip():
                out.append("")
            out.append(line)
        open(path, "w").write("\n".join(out))
        print(f"{path}: +{len(insert)}")


if __name__ == "__main__":
    main()
