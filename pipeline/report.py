"""Turn the measured swing data into a written coaching report with one text-only LLM call."""

from __future__ import annotations

import json
import re

import numpy as np

from pipeline import checks, cursor_client
from pipeline.hexagon import DIMENSIONS as HEX
from pipeline.hexagon import overall

DIMENSIONS = tuple(name for _, name, _ in HEX)
from pipeline.profile import AGES, HANDED, Profile

# Per-kind coaching focus, so a one-handed backhand is not coached like a two-hander.
KIND_FOCUS = {
    "forehand": "正手：看非持拍手是否前伸、击球手臂是否舒展、收拍是否过肩。",
    "backhand_one": "单手反拍：看引拍时非持拍手是否扶拍颈、击球时持拍手臂是否伸直、击球后两臂是否向两侧打开。不要用双反的标准（双手贴合）来要求。",
    "backhand_two": "双手反拍：看击球时双手是否握在一起、引拍转体是否充分、收拍是否过肩。不要用单反的标准（手臂伸直、两臂打开）来要求。",
    "serve": "发球：看击球点是否高过头顶、击球时手臂是否伸直、抛球时是否屈膝蓄力。正反手的站位和随挥标准不适用。",
}


def _compact(view: dict) -> dict:
    """Only what the model needs: per-view summary plus a short per-swing table."""
    swings = []
    for s in view["swings"][:12]:
        swings.append(
            {
                "拍": s["index"],
                "类型": s["stroke_label"],
                "时间s": round(s["contact_t"], 1),
                "手腕km/h": s["wrist_kmh"],
                "肘角_引拍": s["elbow_takeback"],
                "肘角_击球": s["elbow_contact"],
                "肘角_随挥": s["elbow_follow"],
                "膝角_击球": s["knee_contact"],
                "重心": s["cog_level"],
                "引拍幅度": s["takeback_level"],
                "预估球速km/h": s.get("ball_kmh"),
                "要点": {k: v for k, v in (s.get("checks") or {}).items() if v is not None},
            }
        )
    return {
        "机位": view["view_label"],
        "持拍手": view["handed_label"],
        "时长s": view["duration_s"],
        "识别率": view["detect_rate"],
        "汇总": view["summary"],
        "技术要点达成": [{"技术": g["label"], "要点": [f"{i['label']} {i['done']}/{i['total']} 拍" for i in g["items"]]}
                     for g in view.get("checks") or []],
        "逐拍": swings,
    }


def merge_hexagon(views: list[dict]) -> list[dict]:
    """Average each dimension over the camera views that could score it, weighted by swing count."""
    out = []
    for i, (key, name, short) in enumerate(HEX):
        vals, ws, basis = [], [], ""
        for v in sorted(views, key=lambda v: -len(v["swings"])):
            d = (v.get("hexagon") or [])[i] if len(v.get("hexagon") or []) > i else {}
            if d.get("score") is not None:
                vals.append(d["score"])
                ws.append(max(1, len(v["swings"])))
            basis = basis or d.get("basis") or ""
        sc = round(float(np.average(vals, weights=ws)), 1) if vals else None
        out.append({"key": key, "name": name, "short": short, "score": sc, "basis": basis})
    return out


def build_prompt(views: list[dict], profile: Profile | str, player: str = "") -> str:
    prof = profile if isinstance(profile, Profile) else Profile.parse(technique=profile)
    data = json.dumps([_compact(v) for v in views], ensure_ascii=False, separators=(",", ":"))
    hexa = merge_hexagon(views)
    radar = json.dumps([{"维度": d["name"], "分": d["score"], "依据": d["basis"]} for d in hexa], ensure_ascii=False, separators=(",", ":"))
    facts = [f"学员：{player}" if player else "", AGES[prof.age],
             f"自评水平 NTRP {prof.level}" if prof.level else "", HANDED[prof.handed] if prof.handed != "auto" else ""]
    who = "，".join(f for f in facts if f) + "。"
    kinds = sorted({s.get("kind") for v in views for s in v["swings"] if s.get("kind") in KIND_FOCUS})
    if not kinds:
        kinds = {"forehand": ["forehand"], "serve": ["serve"]}.get(prof.technique) or (
            (["forehand"] if prof.technique == "mixed" else []) + [checks.kind_of("backhand", prof.backhand)])
    focus = "\n".join(f"- {KIND_FOCUS[k]}" for k in kinds) or "-"
    return f"""你是资深网球教练。下面是从训练录像里测出来的骨骼数据和六维评分，请据此写一份测评报告。
不要读写文件，不要运行任何命令，直接回答。

{who}训练内容：{prof.technique_label}（学员上传时自己选的，以此为准）。
这次重点看：
{focus}
数据说明：肘角单位是度（180 为伸直）；手腕速度、预估球速是按机位距离换算的估算值；重心分 5 级（非常稳定→非常不稳定）；引拍幅度分 3 级（充分/正常/不足）。
六维评分（1–5 分，已由测量算好，不要改分）：{radar}
逐拍数据：{data}

要求：
- 只根据数据写，数据里没有的不要编。引用 1–3 个关键数字即可，不要罗列全部。
- 语气鼓励、具体，学员和家长都能看懂。短句，大白话。
- NTRP 按定点球技术动作给出一个保守估计（如 2.5、3.0），宁低勿高；学员有自评水平时，在 ntrp_note 里说明和自评的差别。
- 少儿和青少年按同龄标准评价，用词更简单、多鼓励。
- 技术要点达成情况要在 problems 或 strengths 里体现。
- 六个维度各写一句点评，说清看到了什么、怎么改；分数为空的维度写"这次数据不够"。
- 课包推荐 2–3 条，写清练什么、练多久。

只输出 JSON，不要 markdown：
{{"ntrp":"3.0","ntrp_note":"一句话说明依据","headline":"20 字以内的一句话结论","summary":"100–160 字总评","dimensions":[{{"name":"{DIMENSIONS[0]}","comment":"…"}}],"strengths":["…"],"problems":["…"],"drills":["…"],"courses":[{{"name":"…","detail":"…"}}]}}"""


def parse(text: str) -> dict | None:
    if not text:
        return None
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S)
    if m:
        raw = m.group(1)
    else:
        a, b = raw.find("{"), raw.rfind("}")
        if a < 0 or b <= a:
            return None
        raw = raw[a : b + 1]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _lines(v, limit=5) -> list[str]:
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()][:limit]


def normalize(data: dict, hexa: list[dict] | None = None) -> dict:
    """Scores always come from measurement (`hexa`); the model only contributes comments."""
    by_name = {}
    for d in data.get("dimensions") or []:
        if isinstance(d, dict) and d.get("name"):
            by_name[str(d["name"]).strip()] = d
    hexa = hexa or [{"name": n, "score": None} for n in DIMENSIONS]
    dims = []
    for h in hexa:
        d = by_name.get(h["name"]) or {}
        dims.append({"name": h["name"], "score": h.get("score"), "comment": str(d.get("comment") or "").strip()})
    courses = []
    for c in data.get("courses") or []:
        if isinstance(c, dict) and (c.get("name") or c.get("detail")):
            courses.append({"name": str(c.get("name") or "").strip(), "detail": str(c.get("detail") or "").strip()})
        elif isinstance(c, str) and c.strip():
            courses.append({"name": c.strip(), "detail": ""})
    out = {
        "ntrp": str(data.get("ntrp") or "").strip() or None,
        "ntrp_note": str(data.get("ntrp_note") or "").strip(),
        "score": overall(dims),
        "headline": str(data.get("headline") or "").strip(),
        "summary": str(data.get("summary") or "").strip(),
        "dimensions": dims,
        "strengths": _lines(data.get("strengths")),
        "problems": _lines(data.get("problems")),
        "drills": _lines(data.get("drills")),
        "courses": courses[:3],
    }
    if not out["summary"]:
        raise ValueError("报告缺少总评")
    return out


def write_report(views: list[dict], technique: Profile | str, player: str = "") -> dict:
    """Blocking call. Returns {"status": "done", ...report} or raises RuntimeError."""
    if not cursor_client.available():
        raise RuntimeError("报告服务未配置（CURSOR_API_KEY / CURSOR_SANDBOX_REPO_URL）")
    prompt = build_prompt(views, technique, player)
    hexa = merge_hexagon(views)
    text, status, sec = cursor_client.ask(prompt)
    parsed = parse(text)
    print(f"[report] {status} in {sec:.1f}s json={bool(parsed)}", flush=True)
    if not parsed:
        raise RuntimeError("AI 报告生成超时，请点「重新生成报告」" if status == "TIMEOUT" else "AI 报告格式异常，请点「重新生成报告」")
    try:
        out = normalize(parsed, hexa)
    except ValueError as exc:
        raise RuntimeError("AI 报告不完整，请点「重新生成报告」") from exc
    out["model"] = cursor_client.model_id()
    out["elapsed_s"] = round(sec, 1)
    return out
