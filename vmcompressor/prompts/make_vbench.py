"""Makes vbench.json from VBench's own category lists. The choice is a fixed random draw, so nobody picks favourites.
  python make_vbench.py FOLDER_WITH_THE_LISTS COMMIT"""
import json
import random
import sys
from pathlib import Path

TYPES = ("animal", "architecture", "food", "human", "lifestyle", "plant", "scenery", "vehicles")
src, commit, out = Path(sys.argv[1]), sys.argv[2], []
for kind in TYPES:
    short, long = ([x.strip() for x in (src / f).read_text(encoding="utf-8").splitlines() if x.strip()] for f in (f"{kind}.txt", f"{kind}_long.txt"))
    if len(short) != len(long):
        raise SystemExit(f"{kind}: {len(short)} short and {len(long)} long prompts")
    # The text is the seed (the first name of this tool). Changing it changes the draw.
    for i, line in enumerate(random.Random(f"moe-cut {kind}").sample(range(len(short)), 7)):
        out.append({"name": f"{kind}_{line + 1:03d}", "type": kind, "use": "choose" if i < 4 else "test", "text": long[line], "short": short[line]})
Path(__file__).with_name("vbench.json").write_text(json.dumps({
    "about": "A fixed random draw from the VBench category prompts, 4 to choose the experts and 3 to test per category. The number in the name is the line in "
             "VBench's list. 'text' is VBench's own longer version, 'short' the original.",
    "source": f"https://github.com/Vchitect/VBench, commit {commit}, Apache License 2.0", "prompts": out}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(len(out), "prompts")
