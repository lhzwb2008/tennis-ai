"""One analysis job: pose pass → metrics (shown at once) → AI report and skeleton video in parallel."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from pipeline import oss
from pipeline.brand import get as get_brand
from pipeline.env import ROOT, env_float
from pipeline.metrics import analyze_track
from pipeline.pose import PoseModel, Track, build_track, default_weights, fix_back_laterality, select_player
from pipeline.render import Renderer, open_encoder, output_size
from pipeline.hexagon import overall
from pipeline.profile import Profile
from pipeline.report import merge_hexagon, write_report

ProgressCb = Callable[[dict], None]
ANALYSIS_MAX_FPS = 60.0

_MODEL: PoseModel | None = None
_MODEL_LOCK = threading.Lock()


def get_model() -> PoseModel:
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            _MODEL = PoseModel(default_weights(ROOT))
        return _MODEL


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _probe(path: Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频 {path.name}，请换一个文件再试")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (1.0 < fps < 1000.0):
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return fps, n, w, h


def _frames(path: Path, stride: int, limit: int):
    """Yield (i, frame) for every `stride`-th frame, up to `limit` output frames."""
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
            for _ in range(stride - 1):
                if not cap.grab():
                    return
    finally:
        cap.release()


def _batches(path: Path, stride: int, limit: int, size: int):
    """Decode on a background thread so the GPU never waits for the decoder."""
    q: queue.Queue = queue.Queue(maxsize=4)

    def run():
        buf = []
        try:
            for _, f in _frames(path, stride, limit):
                buf.append(f)
                if len(buf) >= size:
                    q.put(buf)
                    buf = []
            if buf:
                q.put(buf)
        finally:
            q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while True:
        b = q.get()
        if b is None:
            return
        yield b


def pose_pass(path: Path, view_hint: str | None, on_frac: Callable[[float], None]) -> tuple[Track, dict]:
    fps, n_total, w, h = _probe(path)
    stride = max(1, int(round(fps / ANALYSIS_MAX_FPS)))
    afps = fps / stride
    max_s = env_float("MAX_SECONDS", 600.0)
    limit = int(max_s * afps)
    expected = min(limit, n_total // stride) if n_total > 0 else limit
    model = get_model()
    bs = 32 if model.device == "cuda" else 8
    cands: list[np.ndarray] = []
    for batch in _batches(path, stride, limit, bs):
        if not w or not h:
            h, w = batch[0].shape[:2]
        cands.extend(model.infer(batch))
        on_frac(min(1.0, len(cands) / max(expected, 1)))
    if not cands:
        raise RuntimeError(f"{path.name} 没有可用画面，请换一段再试")
    rows = select_player(cands, w, h)
    if view_hint == "back":
        rows = fix_back_laterality(rows)
    track = build_track(rows, afps, w, h)
    meta = {"src_fps": round(fps, 2), "stride": stride, "frames": len(cands), "width": w, "height": h,
            "truncated": n_total // stride > limit}
    return track, meta


def render_pass(path: Path, stride: int, track: Track, ana, out_dir: Path, tag: str, on_frac, brand: str = "qido") -> dict:
    size = output_size(track.width, track.height)
    renderer = Renderer(track, ana, size, brand=brand)
    video = out_dir / f"skeleton_{tag}.mp4"
    proc = open_encoder(video, size[0], size[1], track.fps)
    want: dict[int, str] = {}
    for sw in ana.swings[:12]:
        want[sw.contact_i] = f"{tag}_s{sw.index:02d}_contact.jpg"
        want[sw.takeback_i] = f"{tag}_s{sw.index:02d}_takeback.jpg"
        want[sw.follow_i] = f"{tag}_s{sw.index:02d}_follow.jpg"
    cover_i = ana.swings[0].contact_i if ana.swings else track.n // 2
    want.setdefault(cover_i, f"{tag}_cover.jpg")
    shots: dict[str, str] = {}

    def emit(i: int, img: np.ndarray) -> None:
        proc.stdin.write(img.tobytes())
        name = want.get(i)
        if name:
            small = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / name), small, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            shots[name] = name
        if i % 30 == 0:
            on_frac(min(1.0, (i + 1) / max(track.n, 1)))

    try:
        with ThreadPoolExecutor(max_workers=3) as ex:
            pending: deque = deque()
            for i, frame in _frames(path, stride, track.n):
                pending.append((i, ex.submit(renderer.draw, frame, i)))
                if len(pending) >= 9:
                    j, fut = pending.popleft()
                    emit(j, fut.result())
            while pending:
                j, fut = pending.popleft()
                emit(j, fut.result())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        rc = proc.wait()
    if rc != 0 or not video.is_file():
        err = proc.stderr.read().decode(errors="replace")[-400:] if proc.stderr else ""
        raise RuntimeError(f"骨骼视频编码失败 {err}")
    cover = want[cover_i]
    return {"video": video.name, "cover": cover if cover in shots else None, "size": list(size)}


class Job:
    """Writes report.json as each stage lands so the page can show data before the AI text."""

    def __init__(self, job_dir: Path, videos: list[tuple[Path, str | None]], technique: Profile | str, player: str,
                 progress: ProgressCb, brand: str = "qido"):
        self.dir = job_dir
        self.videos = videos
        self.profile = technique if isinstance(technique, Profile) else Profile.parse(technique=technique)
        self.technique = self.profile.technique
        self.player = player
        self.progress = progress
        self.lock = threading.Lock()
        self.report: dict = {
            "id": job_dir.name,
            "created_at": _now(),
            "player": player,
            "technique": self.technique,
            "technique_label": self.profile.technique_label,
            "profile": self.profile.public(),
            "brand": get_brand(brand).key,
            "views": [],
            "ai": {"status": "pending"},
            "timings": {},
        }

    def save(self) -> None:
        with self.lock:
            tmp = self.dir / "report.json.tmp"
            tmp.write_text(json.dumps(self.report, ensure_ascii=False, default=_json_default), encoding="utf-8")
            tmp.replace(self.dir / "report.json")

    def _ai(self, views: list[dict]) -> None:
        t0 = time.time()
        try:
            out = write_report(views, self.profile, self.player)
            with self.lock:
                self.report["ai"] = {"status": "done", **out}
        except Exception as exc:  # noqa: BLE001 - surface any failure to the page
            msg = str(exc) if isinstance(exc, RuntimeError) else "AI 报告生成失败"
            print(f"[report] failed: {exc!r}", flush=True)
            with self.lock:
                self.report["ai"] = {"status": "error", "message": msg}
        with self.lock:
            self.report["timings"]["ai_s"] = round(time.time() - t0, 1)
        self.save()

    @classmethod
    def load(cls, job_dir: Path) -> "Job":
        report = json.loads((job_dir / "report.json").read_text(encoding="utf-8"))
        prof = Profile.from_dict(report.get("profile") or {"technique": report.get("technique")})
        job = cls(job_dir, [], prof, report.get("player") or "", lambda _p: None, brand=report.get("brand") or "qido")
        job.report = report
        return job

    def regenerate_ai(self) -> None:
        with self.lock:
            self.report["ai"] = {"status": "pending"}
        self.save()
        self._ai([v["data"] for v in self.report["views"]])

    def run(self) -> dict:
        t0 = time.time()
        n = len(self.videos)
        tracks = []
        for k, (path, view_hint) in enumerate(self.videos):
            def frac(f, k=k):
                self.progress({"stage": "pose", "progress": int(3 + 57 * (k + f) / n),
                               "message": f"骨骼识别中{'（' + str(k + 1) + '/' + str(n) + '）' if n > 1 else ''}…"})

            frac(0.0)
            track, meta = pose_pass(path, view_hint, frac)
            ana = analyze_track(track, self.profile, view_hint)
            tag = ana.view if all(t[2].view != ana.view for t in tracks) else f"{ana.view}{k}"
            tracks.append((path, meta, ana, track, tag))
            self.report["views"].append({"tag": tag, "source": path.name, "meta": meta, "data": ana.public(),
                                         "video": None, "cover": None})
        self.report["timings"]["pose_s"] = round(time.time() - t0, 1)
        total_swings = sum(len(t[2].swings) for t in tracks)
        self.report["n_swings"] = total_swings
        hexa = merge_hexagon([v["data"] for v in self.report["views"]])
        self.report["hexagon"] = hexa
        self.report["score"] = overall(hexa)
        self.save()
        self.progress({"stage": "render", "progress": 62, "message": f"识别到 {total_swings} 拍，正在生成骨骼视频和 AI 报告…",
                       "data_ready": True})

        views_data = [v["data"] for v in self.report["views"]]
        ai_thread = None
        if total_swings:
            ai_thread = threading.Thread(target=self._ai, args=(views_data,), daemon=True)
            ai_thread.start()
        else:
            self.report["ai"] = {"status": "error", "message": "没有识别到完整挥拍。请换一段人更清楚、挥拍更完整的录像。"}

        t1 = time.time()
        for k, (path, meta, ana, track, tag) in enumerate(tracks):
            def frac(f, k=k):
                self.progress({"stage": "render", "progress": int(62 + 28 * (k + f) / n),
                               "message": "正在生成骨骼视频，AI 同时在写报告…"})

            out = render_pass(path, meta["stride"], track, ana, self.dir, tag, frac, self.report["brand"])
            with self.lock:
                self.report["views"][k]["video"] = out["video"]
                self.report["views"][k]["cover"] = out["cover"]
            self.save()
        with self.lock:
            self.report["timings"]["render_s"] = round(time.time() - t1, 1)
        self.save()
        self._mirror_to_oss()

        if ai_thread is not None:
            self.progress({"stage": "ai", "progress": 92, "message": "骨骼视频已就绪，AI 报告马上好…", "video_ready": True})
            ai_thread.join()
        with self.lock:
            self.report["timings"]["total_s"] = round(time.time() - t0, 1)
        self.save()
        return self.report

    def _mirror_to_oss(self) -> None:
        """Upload videos in the background; the page switches to OSS links once they land."""
        if not oss.configured():
            return

        def run():
            for v in list(self.report["views"]):
                if not v.get("video"):
                    continue
                try:
                    key = oss.upload(self.dir / v["video"], oss.object_key(self.dir.name, v["video"]))
                    with self.lock:
                        v["video_oss_key"] = key
                    self.save()
                except Exception as exc:  # noqa: BLE001
                    print(f"[oss] upload failed: {exc!r}", flush=True)

        threading.Thread(target=run, daemon=True).start()


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
