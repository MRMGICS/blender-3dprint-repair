"""Lightweight UTF-8 JSONL stage timing logger for blender-3dprint-repair scripts.

Zero external dependencies (works inside Blender Python and standalone Python 3).
- Writes an immediate 'start' line (flushed) before a stage begins so crashes/interrupts are traceable.
- Writes an 'end' line with timezone-aware ISO-8601 timestamps and monotonic duration (safe across midnight/NTP jumps).
- Tracks per-(stage, substage) attempt counts across separate process runs appending to the same JSONL file.
- Completely no-op when log_path is None or empty.

Python usage:
    from timing_log import TimingLogger
    tlog = TimingLogger(args.timing_log)
    with tlog.stage("verify", meta={"stl": args.stl}) as rec:
        with tlog.stage("verify", substage="gate1_import") as sub:
            ...
            sub.set_meta(verts=12345)
        rec.set_meta(result="ok")

CLI usage:
    python timing_log.py summarize --log scratch/timing.jsonl
    python timing_log.py record --log scratch/timing.jsonl --event start --stage session
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
import sys
import time


def _default_wall_now():
    return datetime.now().astimezone()


class StageRecord:
    """Mutable handle yielded by TimingLogger.stage() to attach end-of-stage metadata."""

    def __init__(self, stage, substage, attempt, started_at):
        self.stage = stage
        self.substage = substage
        self.attempt = attempt
        self.started_at = started_at
        self.meta = {}

    def set_meta(self, **kwargs):
        for k, v in kwargs.items():
            if v is not None:
                self.meta[k] = v


class TimingLogger:
    """Append-only UTF-8 JSONL stage logger (no-op when log_path is None/empty)."""

    def __init__(self, log_path=None, wall_clock=None, mono_clock=None):
        self.log_path = log_path if (log_path and str(log_path).strip()) else None
        self._wall_clock = wall_clock or _default_wall_now
        self._mono_clock = mono_clock or time.monotonic
        self._attempts = {}
        if self.log_path:
            self._load_existing_attempts()

    @property
    def enabled(self):
        return self.log_path is not None

    def _load_existing_attempts(self):
        if not os.path.exists(self.log_path):
            return
        try:
            with open(self.log_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("event") == "start":
                        key = (obj.get("stage"), obj.get("substage"))
                        att = obj.get("attempt")
                        prev = self._attempts.get(key, 0)
                        if isinstance(att, int) and att > prev:
                            self._attempts[key] = att
                        else:
                            self._attempts[key] = prev + 1
        except OSError:
            pass

    def _next_attempt(self, stage, substage):
        key = (stage, substage)
        att = self._attempts.get(key, 0) + 1
        self._attempts[key] = att
        return att

    def _append(self, payload):
        if not self.log_path:
            return
        parent = os.path.dirname(os.path.abspath(self.log_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False)
        with open(self.log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()

    def write_event(self, event, stage, substage=None, status=None, exit_code=None, error=None, duration_sec=None, meta=None, attempt=None):
        """Directly append a start/end event (useful for standalone CLI markers)."""
        if not self.log_path:
            return None
        now_iso = self._wall_clock().isoformat(timespec="milliseconds")
        if event == "start":
            att = attempt if attempt is not None else self._next_attempt(stage, substage)
            payload = {
                "event": "start",
                "stage": stage,
                "substage": substage,
                "attempt": att,
                "started_at": now_iso,
                "pid": os.getpid(),
                "meta": dict(meta) if meta else {},
            }
            self._append(payload)
            return payload
        att = attempt if attempt is not None else self._attempts.get((stage, substage), 1)
        payload = {
            "event": event,
            "stage": stage,
            "substage": substage,
            "attempt": att,
            "ended_at": now_iso,
            "duration_sec": round(max(0.0, float(duration_sec)), 3) if duration_sec is not None else None,
            "status": status or "ok",
            "exit_code": exit_code if exit_code is not None else (0 if (status or "ok") == "ok" else 1),
            "error": error,
            "pid": os.getpid(),
            "meta": dict(meta) if meta else {},
        }
        self._append(payload)
        return payload

    @contextmanager
    def stage(self, stage, substage=None, meta=None):
        """Context manager recording start immediately and end (ok/failed) with monotonic duration."""
        if not self.log_path:
            yield StageRecord(stage, substage, 1, "")
            return

        att = self._next_attempt(stage, substage)
        t_start_wall = self._wall_clock()
        t_start_iso = t_start_wall.isoformat(timespec="milliseconds")
        t_start_mono = self._mono_clock()
        init_meta = dict(meta) if meta else {}
        rec = StageRecord(stage, substage, att, t_start_iso)
        rec.meta.update(init_meta)

        self._append(
            {
                "event": "start",
                "stage": stage,
                "substage": substage,
                "attempt": att,
                "started_at": t_start_iso,
                "pid": os.getpid(),
                "meta": init_meta,
            }
        )

        status = "ok"
        exit_code = 0
        err_msg = None
        try:
            yield rec
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            if code != 0:
                status = "failed"
                exit_code = code
                err_msg = f"SystemExit({exc.code})"
            raise
        except BaseException as exc:
            status = "failed"
            exit_code = 1
            err_msg = f"{type(exc).__name__}: {exc}"
            if len(err_msg) > 500:
                err_msg = err_msg[:497] + "..."
            raise
        finally:
            t_end_mono = self._mono_clock()
            t_end_wall = self._wall_clock()
            dur = round(max(0.0, t_end_mono - t_start_mono), 3)
            self._append(
                {
                    "event": "end",
                    "stage": stage,
                    "substage": substage,
                    "attempt": att,
                    "started_at": t_start_iso,
                    "ended_at": t_end_wall.isoformat(timespec="milliseconds"),
                    "duration_sec": dur,
                    "status": status,
                    "exit_code": exit_code,
                    "error": err_msg,
                    "pid": os.getpid(),
                    "meta": rec.meta,
                }
            )


def summarize_timing_log(log_path):
    """Parse a JSONL timing log into structured stage stats, interrupted runs, and wall vs script totals."""
    starts = {}
    completed = []
    timestamps = []
    with open(log_path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            ev = rec.get("event")
            key = (rec.get("stage"), rec.get("substage"), rec.get("attempt"))
            ts_str = rec.get("started_at") if ev == "start" else rec.get("ended_at")
            if ts_str:
                try:
                    timestamps.append(datetime.fromisoformat(ts_str))
                except ValueError:
                    pass
            if ev == "start":
                starts[key] = rec
            elif ev == "end":
                st_rec = starts.pop(key, None)
                dur = rec.get("duration_sec")
                if dur is None and st_rec and st_rec.get("started_at") and rec.get("ended_at"):
                    try:
                        t0 = datetime.fromisoformat(st_rec["started_at"])
                        t1 = datetime.fromisoformat(rec["ended_at"])
                        dur = round(max(0.0, (t1 - t0).total_seconds()), 3)
                    except ValueError:
                        dur = 0.0
                completed.append(
                    {
                        "stage": rec.get("stage"),
                        "substage": rec.get("substage"),
                        "attempt": rec.get("attempt"),
                        "started_at": rec.get("started_at") or (st_rec.get("started_at") if st_rec else None),
                        "ended_at": rec.get("ended_at"),
                        "duration_sec": float(dur or 0.0),
                        "status": rec.get("status", "ok"),
                        "exit_code": rec.get("exit_code", 0),
                        "error": rec.get("error"),
                        "meta": rec.get("meta") or {},
                    }
                )

    interrupted = [
        {
            "stage": k[0],
            "substage": k[1],
            "attempt": k[2],
            "started_at": v.get("started_at"),
            "pid": v.get("pid"),
            "meta": v.get("meta") or {},
        }
        for k, v in starts.items()
    ]

    top_totals = {}
    sub_totals = {}
    script_total_sec = 0.0
    for item in completed:
        if item["substage"] is None:
            st = item["stage"]
            entry = top_totals.setdefault(st, {"attempts": 0, "ok": 0, "failed": 0, "duration_sec": 0.0})
            entry["attempts"] += 1
            if item["status"] == "ok":
                entry["ok"] += 1
            else:
                entry["failed"] += 1
            entry["duration_sec"] = round(entry["duration_sec"] + item["duration_sec"], 3)
            script_total_sec += item["duration_sec"]
        else:
            sk = f"{item['stage']}.{item['substage']}"
            entry = sub_totals.setdefault(sk, {"attempts": 0, "ok": 0, "failed": 0, "duration_sec": 0.0})
            entry["attempts"] += 1
            if item["status"] == "ok":
                entry["ok"] += 1
            else:
                entry["failed"] += 1
            entry["duration_sec"] = round(entry["duration_sec"] + item["duration_sec"], 3)

    wall_span_sec = 0.0
    if len(timestamps) >= 2:
        wall_span_sec = round(max(0.0, (max(timestamps) - min(timestamps)).total_seconds()), 3)

    return {
        "log_path": log_path,
        "wall_span_sec": wall_span_sec,
        "script_total_sec": round(script_total_sec, 3),
        "non_script_gap_sec": round(max(0.0, wall_span_sec - script_total_sec), 3),
        "stages": top_totals,
        "substages": sub_totals,
        "completed_count": len(completed),
        "interrupted": interrupted,
    }


def _print_summary(summary):
    print(f"TIMING SUMMARY: {summary['log_path']}")
    print(
        f"  Wall span: {summary['wall_span_sec']:.3f}s | "
        f"Top-level script total: {summary['script_total_sec']:.3f}s | "
        f"Non-script/wait/think gap: {summary['non_script_gap_sec']:.3f}s"
    )
    if summary["stages"]:
        print("  Stages:")
        for st, info in summary["stages"].items():
            print(
                f"    - {st:24s} {info['duration_sec']:8.3f}s "
                f"(attempts={info['attempts']}, ok={info['ok']}, failed={info['failed']})"
            )
    if summary["substages"]:
        print("  Substages:")
        for sk, info in summary["substages"].items():
            print(
                f"    - {sk:36s} {info['duration_sec']:8.3f}s "
                f"(attempts={info['attempts']}, ok={info['ok']}, failed={info['failed']})"
            )
    if summary["interrupted"]:
        print(f"  INTERRUPTED ({len(summary['interrupted'])} unclosed stage(s)):")
        for it in summary["interrupted"]:
            lbl = f"{it['stage']}.{it['substage']}" if it["substage"] else it["stage"]
            print(f"    ! {lbl} (attempt={it['attempt']}, started_at={it['started_at']}, pid={it['pid']})")


def _main():
    p = argparse.ArgumentParser(description="Record or summarize UTF-8 JSONL repair stage timing logs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summarize", help="Summarize a JSONL timing log.")
    p_sum.add_argument("--log", required=True, help="Path to JSONL timing log.")
    p_sum.add_argument("--json", action="store_true", help="Emit JSON summary instead of text table.")

    p_rec = sub.add_parser("record", help="Manually append a start/end marker event.")
    p_rec.add_argument("--log", required=True, help="Path to JSONL timing log.")
    p_rec.add_argument("--event", choices=["start", "end"], required=True)
    p_rec.add_argument("--stage", required=True)
    p_rec.add_argument("--substage", default=None)
    p_rec.add_argument("--status", choices=["ok", "failed"], default="ok")
    p_rec.add_argument("--exit-code", type=int, default=None)
    p_rec.add_argument("--error", default=None)
    p_rec.add_argument("--duration-sec", type=float, default=None)

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = p.parse_args(argv)
    if args.cmd == "summarize":
        summary = summarize_timing_log(args.log)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            _print_summary(summary)
    elif args.cmd == "record":
        tlog = TimingLogger(args.log)
        tlog.write_event(
            event=args.event,
            stage=args.stage,
            substage=args.substage,
            status=args.status,
            exit_code=args.exit_code,
            error=args.error,
            duration_sec=args.duration_sec,
        )


if __name__ == "__main__":
    _main()
