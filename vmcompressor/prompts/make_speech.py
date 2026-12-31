"""Makes speech.json from the 720 Harvard sentences. The choice is a fixed random draw, so nobody picks favourites.
  python make_speech.py harvard.html      (from https://www.cs.columbia.edu/~hgs/audio/harvard.html)"""
import html
import json
import random
import re
import sys
from pathlib import Path

SPEAKERS = ("A teacher at a chalkboard", "An old fisherman on a pier", "A young woman in a yellow raincoat", "A baker behind a counter", "A news presenter in a studio",
            "A man in a parked car", "A girl with a backpack on a school path", "A doctor in a white coat", "A farmer in front of a barn", "A woman at a kitchen table")
page = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
found = [" ".join(html.unescape(re.sub("<[^>]+>", "", x)).split()) for x in re.findall(r"<li>(.*?)(?=<li>|</ol>|</li>)", page, re.S | re.I)]
if len(found) != 720:
    raise SystemExit(f"Expected 720 sentences and found {len(found)}")
out = []
for i, line in enumerate(random.Random("speech").sample(range(720), 72)):  # the first 48 stay the same with more
    out.append({"name": f"speech_{line + 1:03d}", "type": "speech", "use": "test" if 8 <= i < 48 else "choose",
                "text": f'{SPEAKERS[i % len(SPEAKERS)]} looks into the camera and says: "{found[line]}" Medium shot, daylight. Clear voice, no music.'})
Path(__file__).with_name("speech.json").write_text(json.dumps({
    "about": "A fixed random draw from the 720 Harvard sentences, 32 to choose with and 40 to test: IEEE Recommended Practice for Speech Quality Measurements, "
             "1969. The number in the name is the place in the list. The speakers and scenes are ours.", "prompts": out}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(len(out), "prompts")
