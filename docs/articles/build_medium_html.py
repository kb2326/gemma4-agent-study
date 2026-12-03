"""Build docs/articles/medium-article.html from medium-draft.md, with the three figures embedded.

The page is for copy-paste into Medium: open it in a browser, select all, copy, paste into a new Medium story.
Images are embedded (base64) so the page is self-contained; if Medium drops them on paste, drag the PNGs from
docs/articles/img/ into the story at each "Figure N" caption.
"""
import base64
import re
from pathlib import Path

import markdown

HERE = Path(__file__).parent
md = (HERE / "medium-draft.md").read_text(encoding="utf-8")

# Drop the internal note (the italic block between the subtitle and the first rule).
md = re.sub(r"\n\*Internal note.*?\*\n\n---\n", "\n", md, flags=re.S)
# Drop the trailing links placeholder line.
md = re.sub(r"\n\*Links \(to fill in\).*\*\s*$", "\n", md, flags=re.S)


def fig(n, name, caption):
    data = base64.b64encode((HERE / "img" / name).read_bytes()).decode()
    return (f'\n\n<figure><img src="data:image/png;base64,{data}" alt="{caption}">'
            f"<figcaption>Figure {n}. {caption}</figcaption></figure>\n\n")


anchors = [
    ("Smaller differences are **no measurable difference**.",
     fig(1, "fig1_noise.png", "Change in bugs solved (out of 30) for each setting against its reference run. "
         "The grey band is the run-to-run noise.")) ,
    ("**6 of 8** attempts ran out of time or tool calls, against 0 for the plain model.",
     fig(2, "fig2_adapter.png", "The matched-data adapter on the 8-bug speed check: slower and wordier than both "
         "the plain small model and the big model it learned from.")),
    ("can sometimes write a correct fix for more bugs than any single run shows.",
     fig(3, "fig3_picking.png", "Small model, five runs on the same 30 practice bugs (different settings).")),
]
for anchor, block in anchors:
    assert anchor in md, f"anchor not found: {anchor}"
    md = md.replace(anchor, anchor + block, 1)

body = markdown.markdown(md, extensions=["extra"])
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Engineering an AI coding agent</title>
<style>
  body {{ max-width: 720px; margin: 40px auto; padding: 0 16px; font: 19px/1.6 Georgia, serif; color: #191919;
         background: #fff; }}
  h1 {{ font: 700 34px/1.2 system-ui, sans-serif; }}
  h2 {{ font: 600 24px/1.3 system-ui, sans-serif; margin-top: 1.6em; }}
  figure {{ margin: 1.6em 0; }} img {{ max-width: 100%; height: auto; }}
  figcaption {{ font: 14px/1.4 system-ui, sans-serif; color: #666; text-align: center; margin-top: .4em; }}
  .howto {{ font: 14px/1.5 system-ui, sans-serif; background: #f3f6fb; border-left: 3px solid #257de0;
            padding: 10px 14px; margin-bottom: 2em; }}
</style></head><body>
<div class="howto"><b>How to post:</b> open this file in a browser, press Ctrl+A then Ctrl+C, and paste into a new
Medium story. Delete this blue box after pasting. If any figure doesn't come through, drag the matching PNG from
<code>docs/articles/img/</code> onto its caption. Add your GitHub link at the end.</div>
{body}
</body></html>
"""
(HERE / "medium-article.html").write_text(html, encoding="utf-8")
print("wrote medium-article.html,", len(html) // 1024, "KiB")
