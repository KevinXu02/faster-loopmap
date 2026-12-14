"""Export the public article without the private benchmark dashboard."""

import argparse
import json
import re
import shutil
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
PRIVATE = "https://github.com/KevinXu02/faster-loopmap"
CANONICAL = "https://kevinxu02.github.io/blog/faster-loopmap/"


def public_article():
    html = (SOURCE / "blog.html").read_text()
    html = html.replace(
        "<title>", f'<link rel="canonical" href="{CANONICAL}">\n  <title>', 1
    )
    html = html.replace('href="index.html#scale"', 'href="#results"')
    html = html.replace(
        f'<a class="source" href="{PRIVATE}">Code</a>',
        f'<a href="{PRIVATE}" target="_blank" rel="noopener">Code</a>\n'
        '      <a class="source" href="../../">Home</a>',
    )
    html = html.replace(
        '<a href="index.html?v=full#full">Full benchmarks</a>',
        '<a href="#results">Benchmarks</a>',
    ).replace(f'<a href="{PRIVATE}">GitHub</a>', '<a href="../../">Home</a>')
    html = re.sub(r' <a href="index\.html[^"]*">[^<]+</a>\.', "", html)
    html = html.replace(
        f'<a href="{PRIVATE}">research package</a>', "research package"
    )
    html = re.sub(
        r'<a href="' + re.escape(PRIVATE) + r'/[^"]*">([^<]+)</a>', r"\1", html
    )
    html = html.replace(
        " The measurement record gives frame choices and per-head averages.", ""
    ).replace(
        " See the reproduction guide for sampler offsets, timing "
        "boundaries and dataset revisions.",
        "",
    )
    html = html.replace("Reproduce the experiments</a>", "Experiment setup</a>")
    html = html.replace("Try it on a room</h2>", "Experiment setup</h2>")
    html = html.replace(
        "With the research package installed and access to the <a "
        'href="https://huggingface.co/facebook/loopmap">original '
        "weights</a>, give the program a directory of overlapping photos. "
        "Store Triton’s cache in a persistent directory you control.",
        "We used the <a "
        'href="https://github.com/facebookresearch/loopmap">official '
        "LoopMap implementation</a> and <a "
        'href="https://huggingface.co/facebook/loopmap">original '
        "weights</a> for noncommercial research under the <a "
        'href="loopmap-license.txt">FAIR Noncommercial Research '
        "License</a>. The command below records how we ran the combined "
        "method with our private research package.",
    )
    html = html.replace(
        "Use <code>--no-fuse</code> to try the same schedule with native "
        "operations. Use <code>--method dense</code> for the original "
        "model, or <code>--method camera --max-steps 32 "
        "--early-exit</code> for the dense camera gate. Give each run its "
        "own output file.",
        "For the comparison without fusion, we added "
        "<code>--no-fuse</code>. We used <code>--method dense</code> for "
        "the original model and <code>--method camera --max-steps 32 "
        "--early-exit</code> to test camera stability with full attention.",
    )
    if any(
        term in html
        for term in (f"{PRIVATE}/", ".chatgpt.site", "index.html#", "index.html?")
    ):
        raise ValueError("An internal link remains in the public article")
    return html


def export(destination):
    html = public_article()
    files = set(re.findall(r'(?:src|href)="([\w.-]+\.(?:js|css|webp))', html))
    # The gallery and attention explorer load individual datasets on demand.
    for scene in re.findall(r'<button type="button" data-id="([\w-]+)"', html):
        files.add(f"cloud-{scene}.js")
    for scene in ("study", "nyc_living_room", "ai_031_008"):
        files.update(f"attention-{scene}-{i}.js" for i in [1, 2, 4, 8])
        files.update(f"attention-{scene}-{i}.webp" for i in [0, 1])
    if len([name for name in files if name.startswith("cloud-")]) != 4:
        raise ValueError("Missing a gallery scene")
    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(files):
        source = SOURCE / name
        target = destination / name
        if name == "article-data.js":
            # Skip data for the retired film player.
            data = json.loads(
                source.read_text().split("=", 1)[1].strip().removesuffix(";")
            )
            for key in ("film", "chapters"):
                data.pop(key, None)
            target.write_text("const MEASURED = " + json.dumps(data) + ";\n")
        else:
            shutil.copyfile(source, target)
    shutil.copyfile(
        SOURCE.parent / "LICENSE", destination / "loopmap-license.txt"
    )
    (destination / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
