#!/usr/bin/env python3
"""Task-target table for the own-transport collision filter (plan Rev 6.5, decision 2; scripts/reham_metrics.py).

A TARGET of a task is an object named by an object argument of a condition in the task's subtasks
(third_party/RoboLab/robolab/tasks/benchmark/*.py: Subtask(conditions=[partial(f, object=..., objects=[...], ...)])).
Reference, support and container arguments are not targets. The table covers every task of the archived v8 run's
launch.json (the 120 RoboLab tasks) and is built by static parsing (ast): nothing is imported from RoboLab or Isaac.

Subtask forms in the 120 tasks (ast survey, 2026-12-09; rev65/notes_ot.md):
  Subtask(name=, conditions=<partial | [partial, ...] | {group: partial | [partial, ...]}>, logical=, score=, K=)
  partial(<condition>, object=..., objects=[...], reference_object=..., container=..., ...)
  pick_and_place(object=..., container=..., ...)             composite helpers (robolab/core/task/conditionals.py):
  pick_and_place_on_surface(object=..., surface=..., ...)    each object o becomes object_grabbed(object=o) plus
  pick_and_place_grouped(groups=[{object:, container:}])     object_in_container / object_on_top / ... (object=o)
Every keyword is classified in KEYWORDS; an unknown keyword, call or value form stops the generator, so the table
never has a silent gap.

Cross-checks (report-only; they flag a task, they never change its targets):
  - the success termination(s) of the task (Terminations class, success* DoneTerm params: object / objects /
    groups[].object) name a different object set than the subtasks;
  - an object is a target in one condition and a reference / container / support in another;
  - a target is missing from the task's contact_object_list.

  python scripts/task_targets.py            write scripts/task_targets.json
  python scripts/task_targets.py --check    exit 1 if the file differs from a fresh build
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "third_party" / "RoboLab" / "robolab" / "tasks" / "benchmark"
TASK_LIST = ROOT / "runs" / "robolab120_baseline_seed0" / "launch.json"
OUT = ROOT / "scripts" / "task_targets.json"

RULE = ("target = an object named by an object argument (object=, objects=) of a condition in the task's subtasks; "
        "composite helpers pass their object= to every condition they build; reference, support and container "
        "arguments are not targets")

# keyword -> class. 'target': the names are targets. 'reference' / 'container' / 'support': object names that are not
# targets. 'parameter': not an object name (bools, numbers, modes, frames, the gripper body, the subtask's own fields).
KEYWORDS = {
    "object": "target",
    "objects": "target",
    "reference_object": "reference",
    "container": "container",
    "surface": "support",
    "require_contact_with": "support",  # contact requirement: True / False, or the names the object must touch
    "gripper_name": "parameter",  # the gripper body, not a scene object
    "frame_of_reference": "parameter",
    "mirrored": "parameter",
    "order": "parameter",  # stacked(order=None | 'None' | 'bottom_to_top'): a mode string here
    "require_gripper_detached": "parameter",
    "tolerance": "parameter",
    "z_margin": "parameter",
    "logical": "parameter",
    "K": "parameter",
    "score": "parameter",
    "name": "parameter",
    "conditions": "parameter",  # Subtask(conditions=...): walked for its partials
    "groups": "parameter",  # pick_and_place_grouped(groups=[...]): walked for its object / container entries
    # termination params only (cross-check)
    "distance": "parameter",
    "up_axis": "parameter",
}
COMPOSITES = {  # conditionals.py composite helper -> the reference-class keyword it forwards
    "pick_and_place": "container",
    "pick_and_place_on_surface": "surface",
    "pick_and_place_grouped": "container",
}
NAME_CLASSES = ("target", "reference", "container", "support")

# Reading of every flagged task (2026-12-09, before any Rev 6.5 rerun data). unsure=True: the rule's targets may miss
# an object the task asks to move; the targets still follow the rule.
REVIEW = {
    "BananasInCrateTask": (False, "banana_01 starts in the crate (task file comment); the termination counts it, the "
                                  "subtasks do not move it"),
    "ReorientAllMugsTask": (False, "upright_white_mug starts upright; the termination only requires it to stay so"),
    "ReorientWhiteMugsTask": (False, "upright_white_mug starts upright; the termination only requires it to stay so"),
    "UnstackRubiksCubeTask": (False, "rubiks_cube_bottom is the tower's base and stays on the table"),
    "FoodPackingByColorTask": (True, "the instruction ('Pack yellow objects in right container ...') and the success "
                                     "termination pack sugar_box (yellow) too; the subtasks omit it (and swap the two "
                                     "containers against the termination), so by the rule sugar_box is not a target "
                                     "and its carry counts as a collision"),
}


class TableError(ValueError):
    pass


def _names(node, where):
    """Object names of a keyword value: a str constant or a list/tuple of them. bool/None/number constants carry no
    name (require_contact_with=True). Anything else (variables, expressions) is not resolvable statically: error."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return [node.value]
        if node.value is None or isinstance(node.value, (bool, int, float)):
            return []
    if isinstance(node, (ast.List, ast.Tuple)):
        out = []
        for elt in node.elts:
            if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
                raise TableError(f"{where}: unsupported list element {ast.unparse(elt)!r}")
            out.append(elt.value)
        return out
    raise TableError(f"{where}: unsupported value {ast.unparse(node)!r}")


def _check_parameter(kw, where):
    """A 'parameter' keyword must not hide object names in a form the classification does not expect."""
    if kw.arg in ("conditions", "groups"):
        return
    v = kw.value
    ok = (isinstance(v, ast.Constant) or (isinstance(v, ast.UnaryOp) and isinstance(v.operand, ast.Constant)))
    if not ok:
        raise TableError(f"{where}: parameter {kw.arg}={ast.unparse(v)!r} is not a constant")


class Collector:
    """Walks one task's subtasks expression and records every condition with its object arguments."""

    def __init__(self, task):
        self.task = task
        self.conditions = []  # (function, {class: [names]})
        self.keyword_counts = Counter()

    def _record(self, func, names_by_class):
        self.conditions.append((func, {k: v for k, v in names_by_class.items() if v}))

    def visit(self, node):
        if isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                self.visit(elt)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key is not None and not isinstance(key, ast.Constant):
                    raise TableError(f"{self.task}: non-constant conditions key {ast.unparse(key)!r}")
                self.visit(value)
        elif isinstance(node, ast.Call):
            self.call(node)
        else:
            raise TableError(f"{self.task}: unsupported subtasks element {ast.unparse(node)!r}")

    def call(self, node):
        fn = ast.unparse(node.func)
        where = f"{self.task}: {fn}"
        if fn == "Subtask":
            if node.args:
                raise TableError(f"{where}: positional arguments")
            for kw in node.keywords:
                self._count(fn, kw.arg, where)
                if kw.arg == "conditions":
                    self.visit(kw.value)
                else:
                    _check_parameter(kw, where)
            return
        if fn == "partial":
            if len(node.args) != 1:
                raise TableError(f"{where}: partial needs exactly the condition function positionally")
            func = ast.unparse(node.args[0])
            self._record(func, self._classify(f"partial({func})", node.keywords, f"{self.task}: {func}"))
            return
        if fn in COMPOSITES:
            if node.args:
                raise TableError(f"{where}: positional arguments")
            if fn == "pick_and_place_grouped":
                for kw in node.keywords:
                    self._count(fn, kw.arg, where)
                    if kw.arg != "groups":
                        _check_parameter(kw, where)
                groups = next((kw.value for kw in node.keywords if kw.arg == "groups"), None)
                if not isinstance(groups, (ast.List, ast.Tuple)):
                    raise TableError(f"{where}: groups must be a list literal")
                for grp in groups.elts:
                    if not isinstance(grp, ast.Dict):
                        raise TableError(f"{where}: group {ast.unparse(grp)!r} is not a dict literal")
                    kws = [ast.keyword(arg=k.value, value=v) for k, v in zip(grp.keys, grp.values)
                           if isinstance(k, ast.Constant) and isinstance(k.value, str)]
                    if len(kws) != len(grp.keys):
                        raise TableError(f"{where}: non-constant group key")
                    self._record(fn, self._classify(f"{fn}.groups", kws, where))
                return
            self._record(fn, self._classify(fn, node.keywords, where))
            return
        raise TableError(f"{where}: unknown call in subtasks")

    def _count(self, fn, arg, where):
        if arg not in KEYWORDS:
            raise TableError(f"{where}: unclassified keyword {arg!r}")
        self.keyword_counts[(fn, arg)] += 1

    def _classify(self, fn, keywords, where):
        out = {c: [] for c in NAME_CLASSES}
        for kw in keywords:
            if kw.arg is None:
                raise TableError(f"{where}: **kwargs")
            self._count(fn, kw.arg, where)
            cls = KEYWORDS[kw.arg]
            if cls == "parameter":
                _check_parameter(kw, where)
            else:
                out[cls] += _names(kw.value, f"{where} {kw.arg}")
        return out


def _class_attr(cls_node, name):
    for st in cls_node.body:
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in st.targets):
            return st.value
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == name:
            return st.value
    return None


def _termination_objects(task, classes, cls_node):
    """Object names in the task's success termination(s): params object / objects / groups[].object of every
    class attribute named success* in its Terminations class. None when not statically resolvable."""
    term = _class_attr(cls_node, "terminations")
    if not isinstance(term, ast.Name) or term.id not in classes:
        return None
    names = set()
    found = False
    for st in classes[term.id].body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id.startswith("success") and isinstance(st.value, ast.Call)):
            continue
        params = next((kw.value for kw in st.value.keywords if kw.arg == "params"), None)
        if not isinstance(params, ast.Dict):
            return None
        found = True
        for key, value in zip(params.keys, params.values):
            k = key.value if isinstance(key, ast.Constant) else None
            if k in ("object", "objects"):
                names.update(_names(value, f"{task}: termination {k}"))
            elif k == "groups":
                for grp in value.elts if isinstance(value, (ast.List, ast.Tuple)) else []:
                    for gk, gv in zip(grp.keys, grp.values):
                        if isinstance(gk, ast.Constant) and gk.value == "object":
                            names.update(_names(gv, f"{task}: termination groups"))
    return sorted(names) if found else None


def build(task_list=TASK_LIST, benchmark=BENCHMARK):
    tasks = json.loads(Path(task_list).read_text())["tasks"]
    where = {}  # class name -> (file, {class name: node}) for the task classes
    for path in sorted(Path(benchmark).glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        for name in classes:
            if name in tasks:
                if name in where:
                    raise TableError(f"{name} defined in {where[name][0].name} and {path.name}")
                where[name] = (path, classes)
    missing = [t for t in tasks if t not in where]
    if missing:
        raise TableError(f"task classes not found: {missing}")
    rows, counts, flagged = {}, Counter(), {}
    for task in tasks:
        path, classes = where[task]
        node = classes[task]
        sub = _class_attr(node, "subtasks")
        if sub is None:
            raise TableError(f"{task}: no subtasks attribute in {path.name} (inherited subtasks are not resolved)")
        col = Collector(task)
        col.visit(sub)
        counts.update(col.keyword_counts)
        targets = sorted({n for _, by in col.conditions for n in by.get("target", [])})
        others = {c: sorted({n for _, by in col.conditions for n in by.get(c, [])}) for c in NAME_CLASSES[1:]}
        term = _termination_objects(task, classes, node)
        contact = _class_attr(node, "contact_object_list")
        contact = set(_names(contact, f"{task}: contact_object_list")) if contact is not None else None
        flags = []
        if not targets:
            flags.append("no target object in the subtasks")
        if term is None:
            flags.append("success termination not statically resolvable; no cross-check")
        elif set(term) != set(targets):
            flags.append(f"success termination names {term}, subtasks name {targets} (targets follow the subtasks)")
        both = sorted(set(targets) & {n for c in others.values() for n in c})
        if both:
            flags.append(f"{both} both a target and a reference/container/support")
        if contact is not None and set(targets) - contact:
            flags.append(f"targets {sorted(set(targets) - contact)} not in contact_object_list")
        rows[task] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "targets": targets,
            "non_targets": {c: v for c, v in others.items() if v},
            "conditions": [f"{fn}(" + ", ".join(f"{c}={v}" for c, v in by.items()) + ")" for fn, by in col.conditions],
            "termination_objects": term,
            "flags": flags,
        }
        if task in REVIEW:
            rows[task].update(unsure=REVIEW[task][0], review=REVIEW[task][1])
        if flags:
            flagged[task] = flags
    used = {}
    for (fn, kw), n in sorted(counts.items()):
        used.setdefault(kw, {"class": KEYWORDS[kw], "count": 0, "in": {}})
        used[kw]["count"] += n
        used[kw]["in"][fn] = n
    return {
        "schema": 1,
        "generated_by": "scripts/task_targets.py",
        "rule": RULE,
        "source_dir": str(Path(benchmark).relative_to(ROOT)) if Path(benchmark).is_relative_to(ROOT) else str(benchmark),
        "task_list": str(Path(task_list).relative_to(ROOT)) if Path(task_list).is_relative_to(ROOT) else str(task_list),
        "tasks_total": len(tasks),
        "keywords": used,
        "flagged": flagged,
        "unsure": sorted(t for t in flagged if REVIEW.get(t, (True,))[0]),  # flagged and not reviewed as fine
        "tasks": rows,
    }


def render(table):
    return json.dumps(table, indent=1, ensure_ascii=False) + "\n"


def load(path=OUT):
    """{task: frozenset(targets)} from the written table (v9_metrics' reader)."""
    data = json.loads(Path(path).read_text())
    return {t: frozenset(r["targets"]) for t, r in data["tasks"].items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the written file instead of writing it")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    table = build()
    text = render(table)
    if a.check:
        same = a.out.is_file() and a.out.read_text() == text
        print(f"{a.out}: {'up to date' if same else 'DIFFERS from a fresh build'}")
        return 0 if same else 1
    a.out.write_text(text)
    kw = ", ".join(f"{k}={v['class']} ({v['count']})" for k, v in table["keywords"].items())
    print(f"wrote {a.out}: {len(table['tasks'])} tasks, {len(table['flagged'])} flagged\nkeywords: {kw}")
    for task, flags in table["flagged"].items():
        row = table["tasks"][task]
        print(f"  FLAG {task}{' (UNSURE)' if task in table['unsure'] else ''}: " + "; ".join(flags)
              + (f" | review: {row['review']}" if "review" in row else " | not reviewed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
