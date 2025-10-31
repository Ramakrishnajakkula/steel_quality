from __future__ import annotations

from pathlib import Path
from typing import List, Optional
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from scripts.predict import InferenceBundle, load_inference_bundle, run_inference

app = Flask(__name__)

# Load model + feature assets once at startup for fast inference.
BUNDLE: InferenceBundle = load_inference_bundle()

UPLOAD_FOLDER = Path(app.root_path) / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

_SAMPLE_COLUMNS = ["filepath", "split", "label"]
_SAMPLE_RECORDS: List[dict] = (
    BUNDLE.manifest[_SAMPLE_COLUMNS].to_dict("records") if not BUNDLE.manifest.empty else []
)
_SAMPLE_RECORDS.sort(key=lambda row: (row["split"], row["label"], row["filepath"]))
_DEFAULT_TOP_K = 4


@app.route("/", methods=["GET", "POST"])
def index():
    prediction: Optional[dict] = None
    error: Optional[str] = None
    selected: Optional[str] = None
    top_k_value = _DEFAULT_TOP_K

    if request.method == "POST":
        selected = request.form.get("sample_id", "").strip() or None
        upload = request.files.get("upload")
        top_k_raw = request.form.get("top_k", str(_DEFAULT_TOP_K)).strip()

        try:
            top_k_value = max(1, int(top_k_raw))
        except ValueError:
            error = "Top-k must be an integer."

        if not error:
            has_selection = bool(selected)
            has_upload = bool(upload and upload.filename)
            if has_selection and has_upload:
                error = "Choose either a manifest sample or upload a new image, not both."
            elif not has_selection and not has_upload:
                error = "Select a sample from the list or upload an image to analyse."
            else:
                try:
                    if has_upload:
                        filename = secure_filename(upload.filename) or "uploaded.jpg"
                        suffix = Path(filename).suffix or ".jpg"
                        stored_name = f"{uuid4().hex}{suffix}"
                        stored_path = UPLOAD_FOLDER / stored_name
                        upload.save(stored_path)
                        prediction = run_inference(
                            BUNDLE,
                            image_path=stored_path,
                            top_k=top_k_value,
                        )
                        prediction["display_url"] = url_for("static", filename=f"uploads/{stored_name}")
                        prediction["display_caption"] = stored_path.name
                    else:
                        prediction = run_inference(BUNDLE, sample_id=selected, top_k=top_k_value)
                        sanitized = prediction["sample_id"].replace("\\", "/")
                        prediction["display_url"] = url_for("preview", sample_id=sanitized)
                        prediction["display_caption"] = prediction["sample_id"]
                except Exception as exc:  # pragma: no cover - handled for UX
                    error = str(exc)

    return render_template(
        "index.html",
        samples=_SAMPLE_RECORDS,
        selected=selected,
        prediction=prediction,
        error=error,
        default_top_k=top_k_value,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    sample_id = str(payload.get("sample_id", "")).strip()
    top_k_raw = payload.get("top_k", _DEFAULT_TOP_K)

    if not sample_id:
        return jsonify({"error": "sample_id is required"}), 400

    try:
        top_k_value = max(1, int(top_k_raw))
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be an integer"}), 400

    try:
        result = run_inference(BUNDLE, sample_id, top_k=top_k_value)
    except Exception as exc:  # pragma: no cover - API error path
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


@app.get("/preview/<path:sample_id>")
def preview(sample_id: str):
    normalized = Path(sample_id)
    # Guard against path traversal by resolving against the known dataset root.
    try:
        candidate = (BUNDLE.image_root / normalized).resolve(strict=True)
        candidate.relative_to(BUNDLE.image_root.resolve())
    except Exception:
        abort(404)
    return send_file(candidate)


if __name__ == "__main__":
    app.run(debug=True)
