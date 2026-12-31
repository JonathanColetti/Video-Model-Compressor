"""Makes vbench_full.json (all 946 VBench prompts) and benchmark.json (84 of them, more than half with movement) from VBench's own lists.
The choice is a fixed random draw, so nobody picks favourites.
  python make_benchmark.py VBench_full_info.json all_dimension.txt all_dimension_longer.txt COMMIT"""
import json
import random
import sys
from pathlib import Path

# type of video: (VBench's dimension, how many of it are in the short benchmark)
TYPES = {"motion": ("subject_consistency", 24), "action": ("human_action", 24), "flicker": ("temporal_flickering", 4), "object": ("object_class", 4),
         "objects": ("multiple_objects", 4), "color": ("color", 4), "position": ("spatial_relationship", 4), "scene": ("scene", 4),
         "style": ("appearance_style", 4), "camera": ("temporal_style", 4), "mixed": ("overall_consistency", 4)}
info = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
short, long = ([x.strip() for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()] for f in sys.argv[2:4])
if len(short) != len(long) or len(info) != len(short) or any(p["prompt_en"].strip() != s for p, s in zip(info, short)):
    raise SystemExit("The lists do not belong together")
full, some = [], []
for kind, (dimension, n) in TYPES.items():
    group = [{"name": f"{kind}_{i:03d}", "type": kind, "use": "test", "text": long[i], "short": short[i], "dimensions": info[i]["dimension"],
              **({"auxiliary_info": info[i]["auxiliary_info"]} if "auxiliary_info" in info[i] else {})}
             for i in range(len(info)) if dimension in info[i]["dimension"]]
    full += group
    some += random.Random(f"benchmark {kind}").sample(group, n)
# With so few videos, every number that fits a video is measured on it.
MOVES, ALL = ["subject_consistency", "motion_smoothness", "dynamic_degree"], ["imaging_quality", "aesthetic_quality"]
some = [dict(p, dimensions=list(dict.fromkeys([*p["dimensions"], *(MOVES if p["type"] in ("motion", "action") else []), *ALL]))) for p in some]
if len({p["name"] for p in full}) != len(info):
    raise SystemExit(f"{len(full)} of {len(info)} prompts have a type")
source = f"https://github.com/Vchitect/VBench, commit {sys.argv[4]}, Apache License 2.0"
for name, prompts, about in (("vbench_full", full, "All 946 VBench prompts."),
                             ("benchmark", some, "84 of the 946 VBench prompts, a fixed random draw: 48 with movement and 4 of each other type.")):
    about += " The number in the name is the place in VBench's list. 'text' is VBench's own longer version, 'short' the original."
    Path(__file__).with_name(f"{name}.json").write_text(json.dumps({"about": about, "source": source, "prompts": prompts}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(name, len(prompts), "prompts")
