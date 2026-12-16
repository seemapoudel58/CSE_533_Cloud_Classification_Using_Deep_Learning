import argparse
import base64
import csv
import json
import random
import re
import sys
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import TypedDict

import httpx
from dotenv import dotenv_values
from langgraph.graph import END, START, StateGraph
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw" / "field_images"
OUTPUT_DIR = ROOT / "data" / "annotations"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
CSV_FIELDS = ("filename", "classification", "annotated_filename", "Reason")

# Zhang et al. (2018), CloudNet, Table 1. DOI: 10.1029/2018GL077787.
CLASSES = {
    "Ac": "Altocumulus: rounded mid-level patches, often gray underneath.",
    "As": "Altostratus: a broad, fairly even gray mid-level sheet.",
    "Cb": "Cumulonimbus: deep thunderstorm tower, often topped by an anvil.",
    "Cc": "Cirrocumulus: fine ripples or banks of tiny white high-level cloudlets.",
    "Ci": "Cirrus: wispy, fibrous, feather-like white streaks.",
    "Cs": "Cirrostratus: thin, milky high-cloud veil that can produce a halo.",
    "Ct": "Contrail: a narrow, typically straight cloud trail left by aircraft.",
    "Cu": "Cumulus: distinct puffy heaps with relatively flat bases.",
    "Ns": "Nimbostratus: a dark, diffuse, thick rain-bearing sheet.",
    "Sc": "Stratocumulus: low banks or rolls of broad gray clumps.",
    "St": "Stratus: a low, flat, uniform layer with a fog-like appearance.",
}

PROMPT = (
    "Classify this ground-based sky photograph into exactly one CCSN cloud class. "
    "Use the visible cloud type most prominent in the image. Consider shape, texture, "
    "layering, and whether the cloud forms a sheet, cells, or a narrow line. "
    "If several types are visible or the image is ambiguous, select the closest match. "
    "Return its case-sensitive class code and one short sentence explaining which "
    "visible features in this image support that class.\n\n"
    + "\n".join(f"{code}: {description}" for code, description in CLASSES.items())
)


class ImageState(TypedDict, total=False):
    path: Path
    jpeg: bytes
    classification: str
    reason: str


def prepare_image(state: ImageState) -> ImageState:
    with Image.open(state["path"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
    return {"jpeg": buffer.getvalue()}


def build_graph(client: httpx.Client, model: str):
    def classify_image(state: ImageState) -> ImageState:
        response = client.post(
            f"models/{model}:generateContent",
            json={
                "contents": [{"parts": [
                    {"text": PROMPT},
                    {"inlineData": {
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(state["jpeg"]).decode("ascii"),
                    }},
                ]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseSchema": {
                        "type": "OBJECT",
                        "properties": {
                            "classification": {"type": "STRING", "enum": list(CLASSES)},
                            "reason": {"type": "STRING"},
                        },
                        "required": ["classification", "reason"],
                    },
                },
            },
        )
        if not response.is_success:
            error = response.json().get("error", {})
            status = error.get("status", "unknown")
            raise ValueError(f"Gemini {model} returned HTTP {response.status_code} ({status})")

        candidates = response.json().get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        payload = json.loads("".join(part.get("text", "") for part in parts if not part.get("thought")))
        code = payload.get("classification")
        reason = payload.get("reason")
        if code not in CLASSES:
            raise ValueError("Gemini did not return a valid CCSN class code")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Gemini did not return an explanation")
        return {"classification": code, "reason": " ".join(reason.split())}

    graph = StateGraph(ImageState)
    graph.add_node("prepare_image", prepare_image)
    graph.add_node("classify_image", classify_image)
    graph.add_edge(START, "prepare_image")
    graph.add_edge("prepare_image", "classify_image")
    graph.add_edge("classify_image", END)
    return graph.compile()


def write_csv(path: Path, rows: dict[str, dict[str, str]]) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows[name] for name in sorted(rows))
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def annotated_path(data_dir: Path, code: str, previous: dict[str, str] | None) -> Path:
    pattern = re.compile(rf"{code}-N(\d{{3,}})-annotated\.jpg")
    if previous:
        previous_path = Path(previous["annotated_filename"])
        if previous_path.parent == Path(code) and pattern.fullmatch(previous_path.name):
            return previous_path

    serials = (
        int(match[1])
        for path in (data_dir / code).iterdir()
        if (match := pattern.fullmatch(path.name))
    )
    return Path(code) / f"{code}-N{max(serials, default=0) + 1:03d}-annotated.jpg"


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify cloud photos with Gemini and LangGraph.")
    parser.add_argument("--nimg", type=int, help="Randomly select this many images. Default: all.")
    parser.add_argument(
        "--model",
        choices=(DEFAULT_MODEL, "gemini-3.8-flash"),
        default=DEFAULT_MODEL,
        help=f"Gemini model (default: {DEFAULT_MODEL}).",
    )
    args = parser.parse_args()

    images = sorted(
        path for path in SOURCE_DIR.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        parser.error(f"No supported images in {SOURCE_DIR}")
    if args.nimg is not None:
        if not 1 <= args.nimg <= len(images):
            parser.error(f"--nimg must be between 1 and {len(images)}")
        images = random.sample(images, args.nimg)

    key = dotenv_values(ROOT / ".env").get("GEMINI_API_KEY")
    if not key:
        parser.error("Set GEMINI_API_KEY in the project's .env file")

    register_heif_opener()
    data_dir = OUTPUT_DIR / "annotated_data"
    for code in CLASSES:
        (data_dir / code).mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "annotations.csv"
    rows = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = {row["filename"]: row for row in csv.DictReader(handle)}
    else:
        write_csv(csv_path, rows)

    succeeded = 0
    with httpx.Client(
        base_url="https://generativelanguage.googleapis.com/v1beta/",
        headers={"x-goog-api-key": key},
        timeout=45,
    ) as client:
        graph = build_graph(client, args.model)
        for index, path in enumerate(images, start=1):
            if index > 1:
                sleep(5)
            try:
                result = graph.invoke({"path": path})
            except (httpx.HTTPError, OSError, ValueError) as error:
                print(f"[{index}/{len(images)}] {path.name}: {error}", file=sys.stderr, flush=True)
                continue

            code = result["classification"]
            previous = rows.get(path.name)
            relative_path = annotated_path(data_dir, code, previous)
            destination = data_dir / relative_path
            destination.write_bytes(result["jpeg"])
            rows[path.name] = {
                "filename": path.name,
                "classification": code,
                "annotated_filename": relative_path.as_posix(),
                "Reason": result["reason"],
            }
            write_csv(csv_path, rows)
            if previous:
                old_code = previous["classification"]
                old_path = Path(previous["annotated_filename"])
                if old_code in CLASSES and old_path.parent == Path(old_code) and old_path != relative_path:
                    (data_dir / old_path).unlink(missing_ok=True)
            succeeded += 1
            print(f"[{index}/{len(images)}] {path.name}: {code}", flush=True)

    print(f"Classified {succeeded}/{len(images)} images. CSV: {csv_path}")
    return int(succeeded != len(images))


if __name__ == "__main__":
    sys.exit(main())
