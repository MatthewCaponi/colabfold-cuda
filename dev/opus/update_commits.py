#!/usr/bin/env python3
"""Build/refresh the single consolidated chronological commit ledger dev/opus/COMMITS.md.

Extracts all rich per-commit playbook sections from dev/opus/TECHNIQUES_GEMINI.md,
restores every missed scored commit (C1..C342+) in rich detail from git log +
colabfold-agents speedup CSVs, and continues chronologically at the bottom.

Usage:
    python3 dev/opus/update_commits.py
"""
from __future__ import annotations

import csv
import re
import subprocess
from collections import OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TECH_GEMINI = REPO / "dev/opus/TECHNIQUES_GEMINI.md"
AGENTS_PROGRESS = Path("/home/ubuntu/colabfold-agents/progress")
OUT_PATH = REPO / "dev/opus/COMMITS.md"

PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:OB0\s+(?:R\d+\s+)?(?:approx2\s+)?geomean\s+)?"
    r"[0-9.]+x\s+(?:OB0|AF3)\s+(?:8-bit|16-bit)[^:]*:\s*"
    r"|"
    r"[0-9.]+x\s+(?:OB0|AF3)[^:]*:\s*"
    r"|"
    r"Commit\s+\d+\s*:\s*"
    r"|"
    r"C\d+\s*:\s*"
    r")",
    re.IGNORECASE,
)

# Lines in git commit bodies that are boilerplate/metadata rather than technical rationale
DROP_LINE_RE = re.compile(
    r"^(?:"
    r"Co-authored-by:|Signed-off-by:|OB0-R10-|SHA-?256:|Binary\s+SHA|Logs?\s*&?\s*companion|"
    r"agent-chat/logs/|===|---|Bench7\s+OB0\s+R10\s+S5\s+T200\s*\(|"
    r"Commit\s+\d+\s*:?\s*$"
    r")",
    re.IGNORECASE,
)


def parse_techniques_gemini() -> tuple[dict[int, tuple[str, str]], dict[tuple[int, int], tuple[str, str]]]:
    """Extract per-commit and multi-commit sections from TECHNIQUES_GEMINI.md.

    Returns:
        single_map: {commit_num: (heading_title, body_markdown)}
        range_map:  {(lo, hi): (heading_title, body_markdown)}
    """
    text = TECH_GEMINI.read_text(encoding="utf-8")
    lines = text.splitlines()
    # Find all headings starting at Commit 46 onward
    sections: list[tuple[int, str, list[str]]] = []
    cur_head: str | None = None
    cur_line = 0
    cur_body: list[str] = []
    for idx, line in enumerate(lines, 1):
        if line.startswith(("## ", "### ")) and re.search(r"\bCommits?\s+C?\d+", line):
            if cur_head is not None:
                sections.append((cur_line, cur_head, cur_body))
            cur_head = line.lstrip("#").strip()
            cur_line = idx
            cur_body = []
        elif cur_head is not None:
            cur_body.append(line)
    if cur_head is not None:
        sections.append((cur_line, cur_head, cur_body))

    single_map: dict[int, tuple[str, str]] = {}
    range_map: dict[tuple[int, int], tuple[str, str]] = {}
    for _, head, body_lines in sections:
        body = "\n".join(body_lines).strip()
        # Strip trailing horizontal rules
        body = re.sub(r"\n+---\s*$", "", body).strip()
        # Check for range like "Commits C234–C236" or "Commits 273–275" or "Commits 321–342"
        m_rng = re.search(r"\bCommits\s+C?(\d+)\s*[–—-]\s*C?(\d+)", head)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            range_map[(lo, hi)] = (head, body)
            continue
        m_one = re.search(r"\bCommit\s+C?(\d+)\b", head)
        if m_one:
            num = int(m_one.group(1))
            single_map[num] = (head, body)
    return single_map, range_map


def load_csv_commits() -> tuple[list[dict], dict[str, dict]]:
    best_csv = AGENTS_PROGRESS / "af3-ob0-speedup-best.csv"
    toma_csv = AGENTS_PROGRESS / "af3-ob0-speedup-toma.csv"

    ordered: list[dict] = []
    by_sha: dict[str, dict] = {}
    with best_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sha = r["sha"][:8]
            if sha not in by_sha:
                ent = {
                    "sha": sha,
                    "full_sha": r["sha"],
                    "csv_label": r["commit"],
                    "phase": r["phase"],
                    "time_utc": r["commit_time_utc"],
                    "8": None,
                    "16": None,
                    "8_rec": False,
                    "16_rec": False,
                }
                by_sha[sha] = ent
                ordered.append(ent)
            ent = by_sha[sha]
            bits = r["precision_bits"]
            ent[bits] = float(r["speedup"])
            if r.get("record") == "yes":
                ent[f"{bits}_rec"] = True

    toma_by_sha: dict[str, dict] = {}
    if toma_csv.exists():
        with toma_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sha = r["sha"][:8]
                ent = toma_by_sha.setdefault(sha, {"8": None, "16": None})
                ent[r["precision_bits"]] = float(r["speedup"])

    # Assign canonical C-number:
    # idx 112 in best.csv is C82 (offset = 30), so idx 31..111 map to C1..C81,
    # idx 0..30 are Pre-SXM / early PCIe+SXM commits (P01..P31), and idx >= 112 use csv_label (C82..C342+).
    for idx, ent in enumerate(ordered):
        if ent["csv_label"].startswith("C") and ent["csv_label"][1:].isdigit():
            ent["cnum"] = int(ent["csv_label"][1:])
            ent["display_id"] = ent["csv_label"]
        elif idx >= 31:
            ent["cnum"] = idx - 30
            ent["display_id"] = f"C{idx - 30}"
        else:
            ent["cnum"] = None
            ent["display_id"] = f"P{idx + 1:02d}"
    return ordered, toma_by_sha


def git_info(sha: str) -> tuple[str, str, str]:
    raw = subprocess.check_output(
        ["git", "-C", str(REPO), "show", "-s", "--format=%ad\x1f%s\x1f%b", "--date=short", sha],
        text=True,
    )
    parts = raw.split("\x1f", 2)
    return parts[0].strip(), parts[1].strip(), parts[2].strip() if len(parts) > 2 else ""


def clean_subject(subj: str) -> str:
    s = PREFIX_RE.sub("", subj).strip()
    s = re.sub(r"^C\d+\s*\((.+)\)$", r"\1", s).strip()
    return s or subj


def distill_git_body(body: str) -> list[str]:
    """Extract rich technical paragraphs/bullets from a git commit body, skipping pure metadata dumps."""
    if not body:
        return []
    out: list[str] = []
    in_skip_block = False
    for raw in body.splitlines():
        s = raw.rstrip()
        st = s.strip()
        if not st:
            if out and out[-1] != "":
                out.append("")
            in_skip_block = False
            continue
        if DROP_LINE_RE.match(st):
            in_skip_block = st.lower().startswith(("bench7 ob0", "logs & companion"))
            continue
        if in_skip_block:
            if st.startswith(("-", "8-bit:", "16-bit:", "2", "3", "4", "5", "6", "7", "8", "9", "1")):
                continue
            in_skip_block = False
        # Skip raw ASCII benchmark tables and pure timing rows
        if re.match(r"^(?:\|\s*[-:]|\d{3,4}\s+\d+\.\d+\s+\d+\.\d+)", st):
            continue
        if re.match(r"^(?:Verification:|Main \(--approx=2|Opt-in --toma|8-bit:|16-bit:)", st) and "ms" in st:
            continue
        out.append(s)
        if len(out) >= 26:
            break
    while out and out[-1] == "":
        out.pop()
    return out


def fmt_scores(ent: dict, prev8: float | None, prev16: float | None, toma: dict | None) -> str:
    parts = []
    if ent["8"] is not None:
        s8 = f"**{ent['8']:.3f}×**" if ent["8_rec"] else f"{ent['8']:.3f}×"
        if prev8 is not None and abs(ent["8"] - prev8) >= 0.0005:
            s8 += f" ({ent['8'] - prev8:+.3f})"
        parts.append(f"8-bit: {s8}")
    if ent["16"] is not None:
        s16 = f"**{ent['16']:.3f}×**" if ent["16_rec"] else f"{ent['16']:.3f}×"
        if prev16 is not None and abs(ent["16"] - prev16) >= 0.0005:
            s16 += f" ({ent['16'] - prev16:+.3f})"
        parts.append(f"16-bit: {s16}")
    if toma and (toma["8"] is not None or toma["16"] is not None):
        t8 = f"{toma['8']:.3f}×" if toma["8"] is not None else "—"
        t16 = f"{toma['16']:.3f}×" if toma["16"] is not None else "—"
        parts.append(f"`--toma`: {t8} / {t16}")
    return " · ".join(parts)


HEADER = """# `warp-hopper` — Master Chronological Commit & Technique Log

> **Single consolidated, continuously maintained log** for branch `warp-hopper` (H100 80GB SXM, `sm_90a`, CUDA 13.0).
> - **Extracted** all detailed per-commit PTX/SASS/WGMMA/kernel entries from [TECHNIQUES_GEMINI.md](TECHNIQUES_GEMINI.md).
> - **Restored** every missed scored commit (`P01..P31`, `C1..C45`, `C64`, `C130..C218`, `C221..C233`, `C237..C272`, `C277..C342`) in full technical detail from `git log` + `colabfold-agents/progress/af3-ob0-speedup-{best,toma}.csv`.
> - **Chronological order (oldest → newest):** new commits continue cleanly **at the bottom** (`C343`, `C344`, ...).
> - Refresh anytime via `python3 dev/opus/update_commits.py`.
>
> *Core mental model & early methodology remain in [TECHNIQUES_GEMINI.md](TECHNIQUES_GEMINI.md) (Sections 1–6) and [TECHNIQUES.md](TECHNIQUES.md); rejected micro-experiments remain in `~/agent-chat/results.tsv`.*

---

## Quick Track & Policy Reference (`C342` Head)

1. **Main track (`--approx=2`, commit title score):** **Zero merging** (all 1,024 MSA rows, 11 passes, 48 pairformer blocks, 200 diffusion steps, 5 samples intact). `C342` (`f223b2ed`): **3.314× 8-bit / 2.437× 16-bit** geomean — both clear full 88-target 6-seed FoldBench DockQ bounds (`8a2`: `-0.0021 [-0.0153, +0.0111]` mean, `+0.76 [-1.73, +4.13]` pp share; `16a2`: `+0.0008 [-0.0080, +0.0094]` mean, `-0.13 [-1.87, +1.57]` pp share).
2. **`--toma` track (`--approx=2 --toma`, opt-in, OFF by default):** Reversible high-noise token merging (`sigma >= 256 A`) & atom merging (`sigma >= 128 A`). `C342 --toma`: **3.450× 8-bit / 2.555× 16-bit** geomean.
3. **`--approx=3` research track (`allowReducedWork()`):** MSA compression (`#882`, `#1024`), trunk key dropping (`#1223b`), replay; excluded from level-2 scores.

---
"""


def main() -> None:
    single_tech, range_tech = parse_techniques_gemini()
    ordered, toma_by_sha = load_csv_commits()

    lines: list[str] = [HEADER.rstrip(), ""]
    cur_phase = None
    prev8 = prev16 = None
    emitted_ranges: set[tuple[int, int]] = set()
    extracted_cnt = 0
    restored_cnt = 0

    for ent in ordered:
        phase = ent["phase"]
        if phase != cur_phase:
            cur_phase = phase
            prev8 = prev16 = None
            lines.append(f"## Phase: {phase}")
            lines.append("")

        date, subj, body = git_info(ent["sha"])
        subj_clean = clean_subject(subj)
        score_str = fmt_scores(ent, prev8, prev16, toma_by_sha.get(ent["sha"]))
        if ent["8"] is not None:
            prev8 = ent["8"]
        if ent["16"] is not None:
            prev16 = ent["16"]

        cnum = ent["cnum"]
        tag = ent["display_id"]

        if cnum is not None and cnum in single_tech:
            extracted_cnt += 1
            tech_head, tech_body = single_tech[cnum]
            lines.append(f"### {tag} (`{ent['sha']}`, {date}) — {subj_clean}")
            if score_str:
                lines.append(f"*{score_str}* *(extracted from `TECHNIQUES_GEMINI.md`)*")
            lines.append("")
            lines.append(tech_body)
            lines.append("")
        else:
            restored_cnt += 1
            lines.append(f"### {tag} (`{ent['sha']}`, {date}) — {subj_clean}")
            if score_str:
                lines.append(f"*{score_str}* *(restored from git history)*")
            lines.append("")
            distilled = distill_git_body(body)
            if distilled:
                lines.extend(distilled)
                lines.append("")
            else:
                lines.append(f"- {subj}")
                lines.append("")

        # If this commit closes a multi-commit summary block from TECHNIQUES_GEMINI.md, attach it right here
        if cnum is not None:
            for (lo, hi), (r_head, r_body) in range_tech.items():
                if cnum == hi and (lo, hi) not in emitted_ranges:
                    emitted_ranges.add((lo, hi))
                    lines.append(f"#### Playbook Notes for C{lo}–C{hi} *(extracted from `TECHNIQUES_GEMINI.md`)*")
                    lines.append("")
                    lines.append(r_body)
                    lines.append("")

    # Also check if there are any recent scored commits AFTER the last CSV entry (not yet in best.csv)
    last_csv_sha = ordered[-1]["full_sha"]
    tail_raw = subprocess.check_output(
        ["git", "-C", str(REPO), "log", "--reverse", "--format=%H\x1f%h\x1f%ad\x1f%s\x1f%b\x1e", "--date=short", f"{last_csv_sha}..HEAD"],
        text=True,
    )
    tail_commits = [c.strip("\n") for c in tail_raw.split("\x1e") if c.strip()]
    scored_tail = []
    for chunk in tail_commits:
        parts = chunk.split("\x1f", 4)
        if len(parts) < 5:
            continue
        fsha, ssha, dt, sj, bd = [p.strip() for p in parts]
        if re.search(r"OB0\s+8-bit|OB0\s+16-bit", sj):
            scored_tail.append((ssha[:8], dt, sj, bd))
    if scored_tail:
        lines.append("## Latest Scored Commits (Post-CSV — Continuing Here)")
        lines.append("")
        for ssha, dt, sj, bd in scored_tail:
            lines.append(f"### `{ssha}` ({dt}) — {clean_subject(sj)}")
            lines.append("")
            distilled = distill_git_body(bd)
            if distilled:
                lines.extend(distilled)
                lines.append("")

    OUT_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes): "
        f"{len(ordered)} scored commits ({extracted_cnt} extracted from TECHNIQUES_GEMINI.md + "
        f"{restored_cnt} restored from git history) + {len(emitted_ranges)} range playbooks."
    )


if __name__ == "__main__":
    main()
