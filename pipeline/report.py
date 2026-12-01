"""Turn the measured swing data into a written coaching report with one text-only LLM call."""

from __future__ import annotations

import json
import re

from pipeline import cursor_client

DIMENSIONS = ("引拍", "击球点", "挥拍速度", "重心", "随挥")
TECHNIQUES = {
    "auto": "自动识别",
    "forehand": "正手定点球",
    "backhand": "反手定点球",
    "serve": "发球",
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
            }
        )
    return {
        "机位": view["view_label"],
        "持拍手": view["handed_label"],
        "时长s": view["duration_s"],
        "识别率": view["detect_rate"],
        "汇总": view["summary"],
        "逐拍": swings,
    }


def build_prompt(views: list[dict], technique: str, player: str = "") -> str:
    data = json.dumps([_compact(v) for v in views], ensure_ascii=False, separators=(",", ":"))
    who = f"学员：{player}。" if player else ""
    dims = "、".join(DIMENSIONS)
    return f"""你是琪哆网球俱乐部的资深教练。下面是 AI 从训练录像里测出来的骨骼数据，请据此写一份测评报告。
不要读写文件，不要运行任何命令，直接回答。

{who}训练内容：{TECHNIQUES.get(technique, "定点球")}。
数据说明：肘角单位是度（180 为伸直）；手腕速度按机位距离换算，是估算值；重心分 5 级（非常稳定→非常不稳定）；引拍幅度分 3 级（充分/正常/不足）。
数据：{data}

要求：
- 只根据数据写，数据里没有的不要编。引用 1–3 个关键数字即可，不要罗列全部。
- 语气鼓励、具体，学员和家长都能看懂。短句，大白话。
- NTRP 按定点球技术动作给出一个保守估计（如 2.5、3.0），宁低勿高。
- 5 个维度（{dims}）各给 1–5 分（可 0.5 一档）和一句话点评；总分为 5 分制。
- 课包推荐 2–3 条，写清练什么、练多久。

只输出 JSON，不要 markdown：
{{"ntrp":"3.0","ntrp_note":"一句话说明依据","score":3.5,"headline":"20 字以内的一句话结论","summary":"100–160 字总评","dimensions":[{{"name":"引拍","score":3.5,"comment":"…"}}],"strengths":["…"],"problems":["…"],"drills":["…"],"courses":[{{"name":"…","detail":"…"}}]}}"""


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


def _score(v, lo=0.0, hi=5.0) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(min(hi, max(lo, x)) * 2) / 2


def _lines(v, limit=5) -> list[str]:
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()][:limit]


def normalize(data: dict) -> dict:
    dims = []
    by_name = {}
    for d in data.get("dimensions") or []:
        if isinstance(d, dict) and d.get("name"):
            by_name[str(d["name"]).strip()] = d
    for name in DIMENSIONS:
        d = by_name.get(name) or {}
        dims.append({"name": name, "score": _score(d.get("score")), "comment": str(d.get("comment") or "").strip()})
    courses = []
    for c in data.get("courses") or []:
        if isinstance(c, dict) and (c.get("name") or c.get("detail")):
            courses.append({"name": str(c.get("name") or "").strip(), "detail": str(c.get("detail") or "").strip()})
        elif isinstance(c, str) and c.strip():
            courses.append({"name": c.strip(), "detail": ""})
    out = {
        "ntrp": str(data.get("ntrp") or "").strip() or None,
        "ntrp_note": str(data.get("ntrp_note") or "").strip(),
        "score": _score(data.get("score")),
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


def write_report(views: list[dict], technique: str, player: str = "") -> dict:
    """Blocking call. Returns {"status": "done", ...report} or raises RuntimeError."""
    if not cursor_client.available():
        raise RuntimeError("报告服务未配置（CURSOR_API_KEY / CURSOR_SANDBOX_REPO_URL）")
    prompt = build_prompt(views, technique, player)
    text, status, sec = cursor_client.ask(prompt)
    parsed = parse(text)
    print(f"[report] {status} in {sec:.1f}s json={bool(parsed)}", flush=True)
    if not parsed:
        raise RuntimeError("AI 报告生成超时，请点「重新生成报告」" if status == "TIMEOUT" else "AI 报告格式异常，请点「重新生成报告」")
    try:
        out = normalize(parsed)
    except ValueError as exc:
        raise RuntimeError("AI 报告不完整，请点「重新生成报告」") from exc
    out["model"] = cursor_client.model_id()
    out["elapsed_s"] = round(sec, 1)
    return out
