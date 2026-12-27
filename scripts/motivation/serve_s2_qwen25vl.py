"""
Local S2 VLM Semantic Grounder Microservice (Qwen2.5-VL-3B-Instruct).
Accepts POST /ground with JSON: {"image_b64": "...", "prompt": "close the single door"}
Returns JSON: {"bboxes": [[x1, y1, x2, y2], ...], "raw": "...", "latency_ms": ...}
where coordinates are normalized to [0, 1] relative to image (W, H).
"""
import io
import re
import json
import glob
import time
import base64
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL = None
PROC = None
DEVICE = "cuda"


def parse_bboxes(text, w, h):
    """Parse Qwen2.5-VL bbox_2d coordinates [x1, y1, x2, y2] (pixel or 0-1000 scale) into [0,1]."""
    boxes = []
    # Match any [n1, n2, n3, n4] pattern
    for m in re.finditer(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", text):
        vals = [float(m.group(i)) for i in range(1, 5)]
        # Qwen2.5-VL outputs native pixel coordinates for the resized image (<=w, <=h) or 0..1000
        if max(vals) <= 1.0:
            x1, y1, x2, y2 = vals
        elif max(vals) <= max(w, h) + 5:
            x1, y1, x2, y2 = vals[0] / w, vals[1] / h, vals[2] / w, vals[3] / h
        else:
            x1, y1, x2, y2 = vals[0] / 1000.0, vals[1] / 1000.0, vals[2] / 1000.0, vals[3] / 1000.0
        x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        if (x2 - x1) > 0.03 and (y2 - y1) > 0.03:
            boxes.append([x1, y1, x2, y2])
    return boxes


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        if self.path != "/ground":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        img = Image.open(io.BytesIO(base64.b64decode(body["image_b64"]))).convert("RGB")
        w, h = img.size
        target_phrase = body.get("prompt", "open cabinet door")

        t0 = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {
                        "type": "text",
                        "text": (
                            f"Locate the {target_phrase} in this image. "
                            "Output ONLY its 2D bounding box as JSON: [{\"bbox_2d\": [x1, y1, x2, y2]}]."
                        ),
                    },
                ],
            }
        ]
        text_prompt = PROC.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = PROC(text=[text_prompt], images=[img], padding=True, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            gen = MODEL.generate(**inputs, max_new_tokens=64, do_sample=False)
        out_ids = gen[0][inputs.input_ids.shape[1]:]
        raw = PROC.decode(out_ids, skip_special_tokens=True)
        boxes = parse_bboxes(raw, w, h)
        ms = (time.perf_counter() - t0) * 1000.0

        resp = json.dumps({"bboxes": boxes, "raw": raw, "latency_ms": ms}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


def main():
    global MODEL, PROC
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--model-dir", type=str, default="")
    args = p.parse_args()

    model_dir = args.model_dir or glob.glob("/data/hf_cache/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/*")[0]
    print(f"Loading S2 Qwen2.5-VL-3B from {model_dir}...", flush=True)
    PROC = AutoProcessor.from_pretrained(model_dir, min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28)
    MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    print(f"S2 Qwen2.5-VL-3B ready on port {args.port}!", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
