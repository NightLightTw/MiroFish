"""Generate locales/zh-TW.json from locales/zh.json with OpenCC (s2twp: Taiwan standard + phrases).
Keys and {placeholders} are kept; only string values are converted. Rerun after zh.json changes."""
import json, re, sys
from opencc import OpenCC

src, dst = sys.argv[1], sys.argv[2]
cc = OpenCC("s2twp")
PLACEHOLDER = re.compile(r"\{[^{}]*\}")
# s2twp uses programmer vocabulary; plain Taiwanese UI wording reads better here.
OVERRIDES = {"型別": "類型", "工作臺": "工作台", "平臺": "平台", "例項": "實例", "引數": "參數", "訪問我們": "造訪我們"}


def convert(s: str) -> str:
    out = _convert(s)
    for old, new in OVERRIDES.items():
        out = out.replace(old, new)
    return out


def _convert(s: str) -> str:
    parts = PLACEHOLDER.split(s)
    holes = PLACEHOLDER.findall(s)
    out = cc.convert(parts[0])
    for hole, part in zip(holes, parts[1:]):
        out += hole + cc.convert(part)
    return out


def walk(node):
    if isinstance(node, dict):
        return {k: walk(v) for k, v in node.items()}
    if isinstance(node, list):
        return [walk(v) for v in node]
    return convert(node) if isinstance(node, str) else node


data = json.load(open(src, encoding="utf-8"))
out = walk(data)


def keys(n, prefix=""):
    if isinstance(n, dict):
        for k, v in n.items():
            yield from keys(v, prefix + k + ".")
    else:
        yield prefix, n


a, b = dict(keys(data)), dict(keys(out))
assert a.keys() == b.keys(), "key set changed"
for k in a:
    if isinstance(a[k], str):
        assert PLACEHOLDER.findall(a[k]) == PLACEHOLDER.findall(b[k]), f"placeholder changed: {k}"
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
open(dst, "a", encoding="utf-8").write("\n")
print("keys:", len(a))
