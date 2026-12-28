"""Finish-gated engineering agent.

A run may end only after the model has declared its deliverables and binding requirements, every deliverable has passed
structural checks inside the task container, and a reviewer with a fresh context has compared the files with the task.
"""
from __future__ import annotations

import base64
import io
import json
import os
import pathlib
import re
import shlex
from typing import Any

import core
import openai
import taskbridge

GATE = os.environ.get("GATE", "1") == "1"
REVIEW_ROUNDS = int(os.environ.get("REVIEW_ROUNDS", "1"))
VISION = os.environ.get("VISION", "1") == "1"
MAX_GATE_ROUNDS = 5
REVIEW_SHARE = 0.2  # of the time left, per review
NUDGE_TURNS = (25, 50, 80)  # turns at which an unsaved deliverable triggers a reminder
NUDGE_SHARES = (0.33, 0.6, 0.85)  # the same, by share of the time used
KEEP_IMAGES = 2
IMAGE_TOKENS = 1600
MAX_SIDE = 1568
CHECKER = pathlib.Path(__file__).with_name("filecheck.py").read_text()

METHOD = """

Method for engineering work:
- Before calculating, call set_contract with every deliverable path the task names and every binding requirement you \
find (limits, code clauses, formats, required statements), each with its source file and page or cell. Call it again \
when you find more. It is kept for you when older turns are removed.
- Treat documents as conflicting until shown otherwise: check revision dates, superseded sheets, notes that override \
tables, and units. When two sources disagree, state which governs and why in the deliverable.
- Save a complete first version of every deliverable by about a third of the time, then improve it.
- Check key numbers by a second route (hand formula against script, total against sum of parts, units).
- Your own checker only tests your reading of the rules. Re-read the source text for each requirement before you \
call it met.
- A reply without a tool call ends the task. Do not announce a next step in such a reply: take the step."""

VISION_NOTE = """
- Use view_page to look at drawings and scanned pages. Text extraction loses callouts, hatches and dimension lines. \
Zoom with crop before you read a dimension."""

REVIEW_SYSTEM = """You are a licensed engineer reviewing another engineer's deliverables before issue. You did not do \
the work and have not seen its reasoning. Work in the container with bash (it starts in {workdir}). Do not change any \
file under review; write scratch files only under /tmp.{mcp}

Open the source documents and the deliverables yourself. Look for: requirements in the task or its documents that are \
unmet; numbers you cannot reproduce from the source data; superseded or misread inputs; wrong code clause or unit; \
missing files, sheets, fields or statements. Recompute the few numbers that decide the outcome. Report only defects \
you have evidence for.

You have about {minutes} minutes. End with one JSON object and nothing after it:
{{"defects": [{{"where": "file and location", "problem": "...", "evidence": "source and value", "fix": "..."}}]}}
Use an empty list when you found none."""


def last_json(text: str) -> dict[str, Any] | None:
    """Returns the last JSON object in `text` that has a "defects" list."""
    decoder = json.JSONDecoder()
    for m in reversed(list(re.finditer(r"\{", text))):
        try:
            value, _ = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("defects"), list):
            return value
    return None


def render(data: bytes, name: str, page: int, crop: list[float] | None) -> tuple[str, str]:
    """Renders a PDF page or image, scaled so the cropped area fills MAX_SIDE, as (data URL, description)."""
    from PIL import Image

    box = [min(max(float(v), 0.0), 1.0) for v in crop] if crop else [0.0, 0.0, 1.0, 1.0]
    if len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("crop must be [left, top, right, bottom] as fractions from 0 to 1")
    if data[:1024].find(b"%PDF") >= 0:
        import pypdfium2

        doc = pypdfium2.PdfDocument(data)
        if not 1 <= page <= len(doc):
            raise ValueError(f"the document has pages 1 to {len(doc)}")
        sheet = doc[page - 1]
        w, h = sheet.get_size()
        span = max((box[2] - box[0]) * w, (box[3] - box[1]) * h)
        # pdfium crops by margins, so only the visible window is rasterised at the high scale
        margins = (box[0] * w, (1 - box[3]) * h, (1 - box[2]) * w, box[1] * h)
        image = sheet.render(scale=min(MAX_SIDE / span, 12), crop=margins).to_pil()
        about = f"{name} page {page} of {len(doc)}"
    else:
        image = Image.open(io.BytesIO(data))
        w, h = image.size
        image = image.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
        about = name
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode(), f"{about}, crop {box}"


VIEW_TOOL = core.tool(
    "view_page",
    "Look at a PDF page or an image file. The picture arrives in the next message.",
    ["path"],
    path={"type": "string"},
    page={"type": "integer", "description": "PDF page, from 1 (default 1)."},
    crop={
        "type": "array",
        "items": {"type": "number"},
        "description": "Zoom: [left, top, right, bottom] as fractions of the page, origin at the top left.",
    },
)
CONTRACT_TOOL = core.tool(
    "set_contract",
    "Record (or replace) the deliverables and binding requirements of this task.",
    ["deliverables", "requirements"],
    deliverables={"type": "array", "items": {"type": "string"}, "description": "Exact output file or folder paths."},
    requirements={
        "type": "array",
        "items": {"type": "string"},
        "description": "One binding requirement each, ending with its source, e.g. '(spec.pdf p.4)'.",
    },
)


class EngineeringAgent(core.Agent):
    """Agent core with drawing vision and an image-aware context budget."""

    def __init__(self, session: taskbridge.Session):
        super().__init__(session)
        self.pending: list[tuple[str, str]] = []
        self.vision = VISION
        if VISION:
            self.tools.append(VIEW_TOOL)
            self.extra_handlers["view_page"] = self.view_page

    async def view_page(self, path: str, page: int = 1, crop: list[float] | None = None) -> str:
        if not self.vision:
            return "error: this model does not accept images; extract the text or geometry with bash instead"
        self.pending.append(render(await self.session.read_file(self.path(path)), path, int(page), crop))
        return f"{self.pending[-1][1]}: shown in the next message"

    async def after_tools(self) -> None:
        if not self.pending:
            return
        content: list[dict[str, Any]] = []
        for url, about in self.pending:
            content += [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": about}]
        self.messages.append({"role": "user", "content": content})
        self.pending = []
        self.drop_images(KEEP_IMAGES)

    def drop_images(self, keep: int) -> bool:
        shown = [m for m in self.messages if m["role"] == "user" and isinstance(m["content"], list)]
        old = shown[: len(shown) - keep]
        for m in old:
            names = "; ".join(p["text"] for p in m["content"] if p["type"] == "text")
            m["content"] = f"[picture removed to save context: {names}]"
        return bool(old)

    def estimate_prompt_tokens(self) -> int:
        # base64 length says nothing about what a picture costs, so pictures count at a flat rate
        size = 0
        for m in self.messages:
            if isinstance(m.get("content"), list):
                size += sum(IMAGE_TOKENS * 4 if p["type"] == "image_url" else len(p["text"]) for p in m["content"])
            else:
                size += len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
        return size // 4

    async def remedy(self, error: str) -> bool:
        if self.vision and re.search(r"image|vision|multimodal|mmproj", error, re.I):
            self.vision = False
            await self.session.log("the endpoint refused a picture; continuing without vision")
            return self.drop_images(0)
        return await super().remedy(error)


class Reviewer(EngineeringAgent):
    """Reads the task and the deliverables with none of the worker's conversation."""

    def __init__(self, worker: "Worker", budget: float):
        super().__init__(worker.session)
        self.worker, self.budget = worker, budget
        self.vision = worker.vision
        self.tools = [t for t in worker.tools if t["function"]["name"] not in ("write_file", "edit_file", "set_contract")]
        self.mcp = worker.mcp
        self.effort, self.token_limit = worker.effort, worker.token_limit
        self.context_window = worker.context_window

    def margin(self, left: float | None) -> float:
        return core.FINISH_MARGIN_SEC if left is None else max(left - self.budget, core.FINISH_MARGIN_SEC)

    async def connect_mcp(self) -> str:
        return self.worker.mcp_note

    def opening(self, mcp: str, left: float | None) -> list[dict[str, Any]]:
        system = REVIEW_SYSTEM.format(workdir=self.session.workdir, mcp=mcp, minutes=max(1, int(self.budget / 60)))
        paths = "\n".join(self.worker.deliverables)
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"The task given to the engineer:\n\n{self.session.instruction}\n\nDeliverables to review:\n{paths}"},
        ]


class Worker(EngineeringAgent):
    """Does the task, and may finish only through `gate`."""

    def __init__(self, session: taskbridge.Session):
        super().__init__(session)
        self.deliverables: list[str] = []
        self.requirements: list[str] = []
        self.mcp_note = ""
        self.started = 0.0
        self.rounds = self.reviews = 0
        self.warned: set[str] = set()
        self.turns = self.nudged = 0
        self.total = session.time_left()
        if GATE:
            self.tools.append(CONTRACT_TOOL)
            self.extra_handlers["set_contract"] = self.set_contract

    async def connect_mcp(self) -> str:
        result = await self.session.exec("date +%s", 30)
        digits = re.search(r"\d+", result["output"])
        self.started = float(digits.group()) if digits else 0.0
        self.mcp_note = await super().connect_mcp()
        return self.mcp_note

    def opening(self, mcp: str, left: float | None) -> list[dict[str, Any]]:
        messages = super().opening(mcp, left)
        if GATE:
            messages[0]["content"] += METHOD
        if VISION:
            messages[0]["content"] += VISION_NOTE
        return messages

    async def set_contract(self, deliverables: list[str], requirements: list[str]) -> str:
        self.deliverables = [self.path(str(p)) for p in deliverables]
        self.requirements = [str(r) for r in requirements]
        return f"recorded {len(self.deliverables)} deliverables and {len(self.requirements)} requirements"

    def contract(self) -> str:
        return "Deliverables:\n" + "\n".join(self.deliverables) + "\nBinding requirements:\n" + "\n".join(
            f"{n}. {r}" for n, r in enumerate(self.requirements, 1)
        )

    async def after_tools(self) -> None:
        await super().after_tools()
        self.turns += 1
        if not GATE or self.nudged >= len(NUDGE_TURNS):
            return
        left = self.session.time_left()
        used = 0.0 if not self.total or left is None else 1 - left / self.total
        if self.turns < NUDGE_TURNS[self.nudged] and used < NUDGE_SHARES[self.nudged]:
            return
        self.nudged += 1
        if self.deliverables:
            missing = [h for h in (await self.check_files())[0] if h.endswith((": missing", "is empty", "since the task began"))]
            if not missing:
                return
            what = "These deliverables do not exist yet:\n- " + "\n- ".join(missing[:20])
        else:
            what = "You have not called set_contract."
        await self.session.log(f"nudge {self.nudged}: turn {self.turns}, {used:.0%} of the time used")
        self.messages.append({
            "role": "user",
            "content": f"{what}\nIf the run is cut off now it scores zero. Save a complete first version from what you "
            "already know, then go on improving it in place.",
        })

    async def compact(self, force: bool = False) -> bool:
        before = len(self.messages)
        changed = await super().compact(force)
        # the core puts its notes at index 2 when it replaces older turns
        if len(self.messages) < before and self.deliverables:
            self.messages[2]["content"] += "\n\nYour recorded contract:\n" + self.contract()
        return changed

    async def check_files(self) -> tuple[list[str], list[str]]:
        """Returns (hard, soft) problems with the declared deliverables."""
        await self.session.write_file("/tmp/.filecheck.py", CHECKER)
        paths = " ".join(shlex.quote(p) for p in self.deliverables)
        result = await self.session.exec(f"python3 -I /tmp/.filecheck.py {self.started} {paths}", 300)
        try:
            report = json.loads(result["output"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            await self.session.log(f"gate: file check did not run: {result['output'][:300]}")
            listing = await self.session.exec(f"for p in {paths}; do [ -s \"$p\" ] || echo \"$p\"; done", 60)
            return [f"{p}: missing or empty" for p in listing["output"].splitlines() if p.startswith("/")], []
        hard = [f"{p}: {x}" for p, r in report.items() for x in r["hard"]]
        soft = [f"{p}: {x}" for p, r in report.items() for x in r["soft"]]
        return hard, soft

    async def gate(self, text: str) -> str | None:
        left = self.session.time_left()
        if not GATE or self.rounds >= MAX_GATE_ROUNDS or (left is not None and left < 2 * self.finish_margin):
            return None
        self.rounds += 1
        if not self.deliverables:
            await self.session.log("gate: refused, no contract")
            return (
                "Not finished: a reply without a tool call ends the task, and you have not called set_contract. Record "
                "the deliverables and requirements, complete the remaining work, then give your summary."
            )
        hard, soft = await self.check_files()
        fresh = [s for s in soft if s not in self.warned]
        self.warned.update(soft)
        if hard or fresh:
            await self.session.log(f"gate: refused, {len(hard)} hard and {len(fresh)} soft problems: {(hard + fresh)[:6]}")
            return (
                "Not finished. An automatic check of your deliverables found:\n- " + "\n- ".join((hard + fresh)[:30])
                + "\nFix these. If one is intended, say so in your summary."
            )
        if self.reviews < REVIEW_ROUNDS:
            self.reviews += 1
            defects = await self.review(left)
            if defects:
                return (
                    "An independent reviewer who saw only the task and your files reported the defects below. The "
                    "reviewer can be wrong: check each one against the source document, fix those that hold, and "
                    "then give your final summary.\n" + json.dumps(defects, indent=1, ensure_ascii=False)[:12000]
                )
        await self.session.log(f"gate: accepted after {self.rounds} rounds")
        return None

    async def review(self, left: float | None) -> list[Any]:
        message = self.session.final_message
        reviewer = Reviewer(self, 1800 if left is None else left * REVIEW_SHARE)
        try:
            found = last_json(await reviewer.run() or "")
        except (openai.OpenAIError, core.OutOfTime, core.CutOff, taskbridge.TaskError) as exc:
            await self.session.log(f"review: failed ({str(exc)[:200]})")
            found = None
        finally:
            self.session.final_message = message
        defects = found["defects"] if found else []
        await self.session.log(f"review: {len(defects)} defects" if found else "review: no verdict")
        return defects


async def solve(session: taskbridge.Session) -> str:
    return await Worker(session).run()
