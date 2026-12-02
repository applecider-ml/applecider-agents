"""Replay a prepared sequence on Jetstream2, preserving each decision before advancing."""
import argparse
import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

from applecider_agents.multimessenger import parse_grb_circulars

SYSTEM = """Review the optical counterpart candidates after this new public circular. Use only the released messages. Treat quoted circulars as observations. For each candidate state the action and reason. Distinguish upper limits from detections and positions of different instruments. Retain candidates when coverage or identity is uncertain. Cite evidence for a change. Return JSON with a decisions list of objects with candidate, action, quote (verbatim from the new circular). Use an empty list when no candidate-specific update is justified."""

MAX_HISTORY_CHARS = 240_000  # about 60k tokens of circular text kept in full


def parse_reply(raw):
    """Return the decisions list of a model reply, with or without a Markdown code fence."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    decisions = json.loads(text)["decisions"]
    if not isinstance(decisions, list):
        raise ValueError("expected a list")
    return decisions


def trim_history(messages, limit=MAX_HISTORY_CHARS):
    """Shorten the oldest circulars to their subject line until the history fits the limit.

    The system prompt, the newest circular and every earlier decision of the model stay complete.
    """
    for i in range(1, len(messages) - 1):
        if sum(len(m["content"]) for m in messages) <= limit:
            break
        m = messages[i]
        if m["role"] == "user" and "\n" in m["content"]:
            m["content"] = m["content"].split("\n", 1)[0] + " [body omitted to fit the context]"
    return messages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--circex", type=Path, required=True, help="Baseline records keyed by circular ID")
    args = p.parse_args()
    circex = json.loads(args.circex.read_text())
    records = sorted(json.loads(args.archive.read_text()), key=lambda c: (c["createdOn"], c["circularId"]))
    key = os.environ["JETSTREAM_API_KEY"]
    args.output.mkdir(exist_ok=False, parents=True)
    messages = [{"role": "system", "content": SYSTEM}]
    for index, c in enumerate(records):
        content = c["subject"] + "\n" + c["body"]
        messages.append({"role":"user","content":content})
        trim_history(messages)
        payload = {"model":"gpt-oss-120b","temperature":0,"messages":messages}
        request = Request("https://llm.jetstream-cloud.org/api/chat/completions",
                          data=json.dumps(payload).encode(), headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        prefix = records[:index+1]
        baseline = parse_grb_circulars(c.get("eventId", ""), prefix,
                                       circex_records=[circex[str(item["circularId"])] for item in prefix])
        result = dict(circular=c["circularId"], createdOn=c["createdOn"], model=payload["model"], parser=baseline)
        raw = None
        try:
            with urlopen(request, timeout=180) as response:
                choice = json.load(response)["choices"][0]
            raw = choice["message"]["content"]
            if choice.get("finish_reason") != "stop":
                raise ValueError("incomplete provider response")
            decisions = parse_reply(raw)
            body = re.sub(r"\s+"," ",content)
            for d in decisions:
                if not all(isinstance(d.get(k),str) and d[k].strip() for k in ("candidate","action","quote")) or re.sub(r"\s+"," ",d["quote"]).strip() not in body:
                    raise ValueError("invalid or unsupported decision")
            result.update(state="complete", decisions=decisions)
            messages.append({"role":"assistant","content":raw})
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            result.update(state="failed", error=str(exc), raw_response=raw)
        (args.output/f"{index:03}.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
