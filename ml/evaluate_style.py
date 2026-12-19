"""Compare the live demo's raw and style rankings on fixed reference photos."""

import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image

from ml.clip_embedder import prepare_rgb_image
from ml.prepare_data import read_product_index
from ml.product_categories import ProductCategory


DEFAULT_MANIFEST = Path(__file__).with_name("fixtures") / "style_review.json"


def load_cases(manifest: Path, dataset: Path) -> list[dict]:
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("The review manifest is empty.")

    index = {
        sample.path: (category, sample.product_id)
        for category in ProductCategory
        for sample in read_product_index(dataset / "Ebay_test.txt", category)
    }
    seen = set()
    for case in cases:
        path = case["image"]
        if path not in index or not (dataset / path).is_file():
            raise ValueError(f"Missing official test image {path} under {dataset}")
        product = index[path]
        if product in seen:
            raise ValueError(f"The reference product appears more than once: {path}")
        seen.add(product)
        case["source"] = product[0].value
        case["target"] = ProductCategory(case["target"]).value
    return cases


def resized_jpeg(image: Image.Image, size: int, quality: int) -> bytes:
    rgb = prepare_rgb_image(image)
    rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
    with BytesIO() as output:
        rgb.save(output, "JPEG", quality=quality)
        return output.getvalue()


def search(api: str, image: bytes, target: str, *, styled: bool) -> dict:
    boundary = uuid4().hex
    header = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="reference.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    )
    body = header.encode() + image + f"\r\n--{boundary}--\r\n".encode()
    params = urlencode({"category": target, "style_reference": str(styled).lower()})
    request = Request(f"{api}/search/with-shopping?{params}", data=body, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    })
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    if styled and not result.get("style_ranked"):
        raise ValueError("The API did not run style ranking. Check that its text model is loaded.")
    if len(result["matches"]) < 3:
        raise ValueError(f"Fewer than three {target} matches. Start and index the demo catalog first.")
    return {**result, "matches": result["matches"][:3]}


def figure(jpeg: bytes, caption: str) -> str:
    encoded = b64encode(jpeg).decode("ascii")
    return (
        f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{escape(caption)}" loading="lazy">'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def review_case(api: str, dataset: Path, case: dict, thumbnails: dict[int, bytes]) -> tuple[dict, str]:
    with Image.open(dataset / case["image"]) as image:
        upload = resized_jpeg(image, 1280, 92)
        reference = resized_jpeg(image, 320, 82)
    raw = search(api, upload, case["target"], styled=False)
    styled = search(api, upload, case["target"], styled=True)

    def ranking(title: str, matches: list[dict]) -> str:
        cards = []
        for match in matches:
            item = int(match["id"])
            if item not in thumbnails:
                with urlopen(f"{api}/items/{item}/image", timeout=30) as response:
                    data = response.read()
                with Image.open(BytesIO(data)) as image:
                    thumbnails[item] = resized_jpeg(image, 320, 82)
            caption = match.get("title") or f'{case["target"].title()} {match["product_id"]}'
            if reasons := match.get("style_reasons"):
                caption += " · " + " · ".join(reasons)
            cards.append(figure(thumbnails[item], caption))
        return f'<div><h3>{title}</h3><div class="results">{"".join(cards)}</div></div>'

    direction = f'{case["source"].title()} → {case["target"].title()}'
    phrase = styled["shopping_query"] or "No phrase returned"
    cues = escape(" · ".join(case["cues"]))
    section = (
        f'<section><h2>{direction} · {escape(case["image"])}</h2>'
        f'<p><b>Visual cues</b> {cues}</p><p><b>Shopping phrase</b> {escape(phrase)}</p>'
        f'<div class="comparison"><div><h3>Reference</h3>{figure(reference, "Reference photo")}</div>'
        f'{ranking("Image similarity", raw["matches"])}'
        f'{ranking("Style ranking", styled["matches"])}</div></section>'
    )
    return {**case, "raw": raw["matches"], "styled": styled["matches"], "shopping_query": styled["shopping_query"]}, section


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8090/api", help="Root URL of the running demo API")
    parser.add_argument("--dataset", type=Path, default=Path("data/Stanford_Online_Products"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("results/style-review"))
    args = parser.parse_args()

    try:
        cases = load_cases(args.manifest, args.dataset)
        results, sections = [], []
        thumbnails = {}
        for index, case in enumerate(cases, 1):
            result, section = review_case(args.api.rstrip("/"), args.dataset, case, thumbnails)
            results.append(result)
            sections.append(section)
            print(f'Reviewed {index}/{len(cases)} · {case["image"]}', flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Style review failed: {error}\n")

    report = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SeatSeek style review</title>
<style>
body { margin: 24px auto; max-width: 1440px; padding: 0 16px; font: 16px system-ui; color: #242822; }
section { border-top: 1px solid #d8d9d2; padding: 12px 0; }
h2 { font-size: 1.15rem; overflow-wrap: anywhere; }
h3 { font-size: 1rem; }
.comparison { display: grid; grid-template-columns: 1fr 3fr 3fr; gap: 16px; }
.results { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
figure { margin: 0; }
img { width: 100%; aspect-ratio: 1; object-fit: contain; background: #f3f2ed; }
figcaption { font-size: .82rem; }
@media (max-width: 850px) { .comparison { grid-template-columns: 1fr; } figure img { max-width: 220px; } }
</style>
<h1>SeatSeek style review</h1>
<p>Compare the first three results in each ranking with the listed visual cues.
Review the shopping phrase against the reference photo and the target category.</p>
"""
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "review.html").write_text(report + "\n".join(sections) + "\n</html>\n", encoding="utf-8")
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Open {args.output / 'review.html'} to review {len(results)} cases.")


if __name__ == "__main__":
    main()
