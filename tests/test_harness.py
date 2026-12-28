import asyncio, io, json, pathlib, subprocess, sys, time, types, zipfile

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import core, harness

CHECK = pathlib.Path(__file__).parents[1] / "filecheck.py"


class Session:
    def __init__(self, root, left=3600):
        self.workdir, self.instruction, self.mcp_servers = str(root), "Write out/result.json", []
        self.limits, self.final_message, self.logs, self.end = {"exec_timeout_sec": 600}, "", [], time.time() + left

    def time_left(self):
        return self.end - time.time()

    async def exec(self, command, timeout_sec=120):
        r = subprocess.run(["bash", "-c", command], cwd=self.workdir, capture_output=True, text=True, timeout=timeout_sec)
        return {"exit_code": r.returncode, "output": r.stdout + r.stderr, "truncated": False, "timed_out": False}

    async def read_file(self, path):
        return pathlib.Path(path).read_bytes()

    async def write_file(self, path, data, append=False):
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode() if isinstance(data, str) else data)
        return p.stat().st_size

    async def log(self, text):
        self.logs.append(text)

    async def usage(self, *a):
        pass


def say(text):
    r = core.Reply()
    r.text, r.finish = text, "stop"
    return r


def call(name, **args):
    r = core.Reply()
    r.calls[0] = {"id": "c", "name": name, "arguments": json.dumps(args), "extra": {}, "function_extra": {}}
    r.finish = "tool_calls"
    return r


def play(monkeypatch, session, script, reviews=1):
    seen, steps = [], iter(script)

    async def stream(self, messages, tool_choice, reserve, head=None):
        seen.append((type(self).__name__, json.loads(json.dumps(messages))))
        return next(steps)

    monkeypatch.setattr(core.Agent, "stream", stream)
    monkeypatch.setattr(harness, "REVIEW_ROUNDS", reviews)
    return asyncio.run(harness.solve(session)), seen


CONTRACT = dict(deliverables=["out/result.json"], requirements=["units in kN (spec p.2)"])


def test_early_stop_is_refused_until_the_file_exists(tmp_path, monkeypatch):
    s = Session(tmp_path)
    final, seen = play(monkeypatch, s, [
        say("Let me check API access."), call("set_contract", **CONTRACT), say("Done"),
        call("write_file", path="out/result.json", content='{"a": 1}'), say("Wrote it"),
        say('{"defects": []}')])
    assert final == "Wrote it"
    assert "set_contract" in seen[1][1][-1]["content"]
    assert "missing" in seen[3][1][-1]["content"]
    assert seen[-1][0] == "Reviewer"


def test_review_defects_return_to_worker_and_final_message_is_the_workers(tmp_path, monkeypatch):
    s = Session(tmp_path)
    final, seen = play(monkeypatch, s, [
        call("set_contract", **CONTRACT), call("write_file", path="out/result.json", content='{"a": 1}'), say("v1"),
        say('Found {x}. {"defects": [{"where": "a", "problem": "unit"}]}'), say("v2 fixed")])
    assert final == "v2 fixed"
    assert "unit" in seen[-1][1][-1]["content"] and seen[-1][0] == "Worker"
    assert not any("requirements" == m.get("role") for m in seen[3][1]) and len(seen[3][1]) == 2


def test_gate_gives_up_after_max_rounds_and_near_deadline(tmp_path, monkeypatch):
    final, seen = play(monkeypatch, Session(tmp_path), [say(f"stop {i}") for i in range(20)])
    assert final == f"stop {harness.MAX_GATE_ROUNDS}"
    s = Session(tmp_path)
    w = harness.Worker(s)
    s.end = time.time() + 60
    assert asyncio.run(w.gate("x")) is None


def test_compaction_keeps_contract_and_drops_old_images(tmp_path, monkeypatch):
    w = harness.Worker(Session(tmp_path))
    asyncio.run(w.set_contract(**CONTRACT))
    w.messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}] + [
        {"role": "assistant" if i % 2 else "user", "content": f"m{i}"} for i in range(20)]

    async def stream(self, *a, **k):
        return say("notes")
    monkeypatch.setattr(core.Agent, "stream", stream)
    assert asyncio.run(w.compact(force=True))
    assert "units in kN" in w.messages[2]["content"]
    for i in range(4):
        w.pending = [("data:image/png;base64," + "A" * 400_000, f"p{i}")]
        asyncio.run(w.after_tools())
    assert sum(isinstance(m["content"], list) for m in w.messages) == harness.KEEP_IMAGES
    assert w.estimate_prompt_tokens() < 5000


def test_unsaved_work_is_nudged_by_turns_and_by_time(tmp_path):
    s = Session(tmp_path)
    w = harness.Worker(s)
    asyncio.run(w.set_contract(**CONTRACT))
    for _ in range(harness.NUDGE_TURNS[0]):
        assert not w.messages
        asyncio.run(w.after_tools())
    assert "do not exist yet" in w.messages[-1]["content"]
    s.end = time.time() + 0.3 * w.total
    asyncio.run(w.after_tools())
    assert len(w.messages) == 2 and w.nudged == 2
    asyncio.run(s.write_file(str(tmp_path / "out/result.json"), "[1]"))
    s.end = time.time() + 0.1 * w.total
    asyncio.run(w.after_tools())
    assert len(w.messages) == 2 and w.nudged == 3


def test_render_image_and_pdf_crop():
    from PIL import Image
    b = io.BytesIO()
    im = Image.new("RGB", (400, 200), "white")
    im.paste("red", (200, 0, 400, 100))
    im.save(b, "PDF")
    import base64
    url, about = harness.render(b.getvalue(), "d.pdf", 1, [0.5, 0, 1, 0.5])
    out = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
    assert out.getpixel((out.width // 2, out.height // 2))[:2] > (200, 0) and out.getpixel((out.width // 2, out.height // 2))[1] < 60
    assert out.width / out.height == __import__("pytest").approx(2, rel=0.05) and "page 1 of 1" in about


def run_check(tmp_path, *paths, start=0):
    r = subprocess.run([sys.executable, "-I", CHECK, str(start), *map(str, paths)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_filecheck(tmp_path):
    S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    def z(name, **members):
        with zipfile.ZipFile(tmp_path / name, "w") as f:
            for k, v in members.items():
                f.writestr(k.replace("__", "/").replace("_xml", ".xml").replace("_json", ".json"), v)
        return tmp_path / name
    formula = z("f.xlsx", xl__worksheets__sheet1_xml=f'<worksheet {S}><sheetData><row><c r="A1"><v>1</v></c><c r="A2"><f>A1*2</f></c></row></sheetData></worksheet>')
    empty = z("e.xlsx", xl__worksheets__sheet1_xml=f"<worksheet {S}><sheetData/></worksheet>")
    doc = z("d.docx", word__document_xml='<w xmlns="u"><t>Result TBD</t></w>')
    bundle = z("b.zip", x_json="{bad")
    ifc = tmp_path / "m.ifc"; ifc.write_text("ISO-10303-21;\nDATA;\nENDSEC;\n")
    good = tmp_path / "ok.json"; good.write_text("[1]")
    r = run_check(tmp_path, formula, empty, doc, bundle, ifc, good, tmp_path / "none.csv")
    get = lambda p, k: r[str(p)][k]
    assert not get(formula, "hard") and "no stored value" in get(formula, "soft")[0]
    assert get(empty, "hard") and "TBD" in get(doc, "soft")[0] and "x.json" in get(bundle, "hard")[0]
    assert get(ifc, "hard") and get(tmp_path / "none.csv", "hard") == ["missing"] and r[str(good)] == {"hard": [], "soft": []}
    assert run_check(tmp_path, good, start=time.time() + 60)[str(good)]["hard"] == ["unchanged since the task began"]
