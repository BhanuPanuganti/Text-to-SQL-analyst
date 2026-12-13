"""Review benchmark candidates by hand, one at a time.

    python scripts/review_candidates.py

For each candidate you see the question, the SQL, the automatic checks and the live
result. Then:
    a  accept      -> goes to dev.jsonl or test.jsonl (split by a hash of the id)
    e  edit SQL    -> opens it in an editor (EDITOR, else Notepad), then re-runs it
    q  edit the question
    d  change difficulty          f  flip "ambiguous" / set the expected clarification
    m  flip "empty expected"      n  add a note
    r  reject (with a reason)     s  skip for now     x  save and exit

What to check: does the SQL answer exactly this question, using the glossary's
definitions? Is the result plausible? Would a user phrase it this way? Is there only
one reasonable reading (unless marked ambiguous)?
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from sql_analyst.config import PROJECT_ROOT, get_settings
from sql_analyst.db.connection import connect_readonly
from sql_analyst.db.executor import QueryError, execute_query
from sql_analyst.db.schema import introspect
from sql_analyst.evaluation.candidates import ambiguity_hint, assign_split, check_candidate
from sql_analyst.evaluation.items import EvalItem, load_items, save_items
from sql_analyst.semantic.glossary import load_glossary

OLIST = PROJECT_ROOT / "eval" / "olist"
CANDIDATES = OLIST / "candidates.jsonl"
REJECTED = OLIST / "rejected.jsonl"


def _edit_text(text: str) -> str:
    editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano")
    with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False, encoding="utf-8") as f:
        f.write(text)
        path = f.name
    try:
        subprocess.call([editor, path])  # waits until the editor is closed
        return Path(path).read_text(encoding="utf-8").strip().rstrip(";")
    finally:
        os.unlink(path)


def _show(item: EvalItem, conn, schema, glossary) -> None:
    print("\n" + "=" * 88)
    flags = [item.difficulty]
    if item.ambiguous:
        flags.append(f"AMBIGUOUS -> '{item.expected_clarification}'")
    if item.empty_expected:
        flags.append("EMPTY EXPECTED")
    print(f"{item.id}  [{', '.join(flags)}]  tags: {', '.join(item.tags) or '-'}")
    print(f"\nQ: {item.question}\n")
    print(item.gold_sql)
    print(f"\nnotes: {item.notes or '-'}")
    hint = ambiguity_hint(glossary, item)
    if hint:
        print(f"! {hint}")
    verdict = check_candidate(conn, schema, item.model_dump() | {"sql": item.gold_sql})
    print(f"check: {'ok' if verdict.ok else 'FAILS'}: {verdict.reason}")
    try:
        result = execute_query(conn, item.gold_sql, timeout_s=30, max_rows=1001)
        df = pd.DataFrame(result.rows, columns=result.columns)
        print(f"\nresult: {len(df)} rows")
        if len(df):
            print(df.head(12).to_string(index=False))
    except QueryError as exc:
        print(f"\nresult: ERROR {exc}")


def main() -> int:
    if not CANDIDATES.exists():
        print("No candidates yet: run python scripts/generate_candidates.py")
        return 1
    settings = get_settings()
    glossary = load_glossary(settings.glossary_path)
    conn = connect_readonly(settings.db_path)
    schema = introspect(conn).to_sqlglot()

    splits = {s: (load_items(OLIST / f"{s}.jsonl") if (OLIST / f"{s}.jsonl").exists() else [])
              for s in ("dev", "test")}  # fmt: skip
    done = {i.id for items in splits.values() for i in items}
    if REJECTED.exists():
        done |= {json.loads(line)["id"] for line in REJECTED.read_text("utf-8").splitlines()
                 if line.strip()}  # fmt: skip
    todo = [c for c in load_items(CANDIDATES) if c.id not in done]
    print(f"{len(todo)} candidates to review; dev {len(splits['dev'])}, test "
          f"{len(splits['test'])} accepted so far.")  # fmt: skip

    for item in todo:
        while True:
            _show(item, conn, schema, glossary)
            choice = input("\n[a]ccept [e]dit-sql [q]uestion [d]ifficulty [f]ambig "
                           "e[m]pty [n]ote [r]eject [s]kip e[x]it > ").strip().lower()  # fmt: skip
            if choice == "a":
                split = assign_split(item.id)
                note = f"reviewed {date.today().isoformat()}"
                item = item.model_copy(
                    update={
                        "reviewed": True,
                        "reviewed_by": "human",
                        "notes": f"{item.notes}; {note}".strip("; "),
                    }
                )
                splits[split].append(item)
                save_items(splits[split], OLIST / f"{split}.jsonl")
                print(f"-> accepted into {split} ({len(splits[split])} items)")
                break
            if choice == "e":
                item = item.model_copy(update={"gold_sql": _edit_text(item.gold_sql)})
            elif choice == "q":
                text = input("new question> ").strip()
                if text:
                    item = item.model_copy(update={"question": text})
            elif choice == "d":
                diff = input("easy/medium/hard> ").strip().lower()
                if diff in ("easy", "medium", "hard"):
                    item = item.model_copy(update={"difficulty": diff})
            elif choice == "f":
                if item.ambiguous:
                    item = item.model_copy(
                        update={"ambiguous": False, "expected_clarification": None}
                    )
                else:
                    label = input("expected clarification (option label)> ").strip()
                    if label:
                        item = item.model_copy(
                            update={"ambiguous": True, "expected_clarification": label}
                        )
            elif choice == "m":
                item = item.model_copy(update={"empty_expected": not item.empty_expected})
            elif choice == "n":
                note = input("note> ").strip()
                if note:
                    item = item.model_copy(update={"notes": f"{item.notes}; {note}".strip("; ")})
            elif choice == "r":
                reason = input("reason> ").strip() or "rejected"
                with REJECTED.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"id": item.id, "question": item.question,
                                        "reason": reason}) + "\n")  # fmt: skip
                break
            elif choice == "s":
                break
            elif choice == "x":
                conn.close()
                return 0
    conn.close()
    print("\nAll candidates reviewed. Next: python scripts/export_examples.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
