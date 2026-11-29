"""Injection tests for jobs/voicetune-fresh.sh's worker-disk pruning (F1) and the push that
runs beside the abort checks (F3). The real functions are cut out of the script by name (the
way jobs/debug-pass.sh does) and run under bash with a stub worker-return.sh; no GPU, no ssh."""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

JOBS = Path(__file__).resolve().parent
SCRIPT = JOBS / "voicetune-fresh.sh"
FUNCS = ["kill_tree", "push_running", "push_reap", "push_bg", "push_wait", "push_stop",
         "prune_checkpoints", "disk_check", "publish_sync", "abort_reason", "backlog_check",
         "acked_checkpoints", "mark_pushed", "push_repairs", "push_publish", "weights_first",
         "push_two_part"]

PRELUDE = r'''
set -euo pipefail
vi_progress() { :; }
push_pid=
FULL_ONLY_RE='  (optimizer\.bin|scheduler\.bin|random_states_0\.pkl)$'
'''


def functions():
    out = []
    for fn in FUNCS:
        cut = subprocess.run(
            ["awk", "-v", f"n={fn}", '$0 ~ "^" n "\\\\(\\\\) \\\\{" { p = 1 } p { print } p && /^\\}/ { exit }',
             str(SCRIPT)], capture_output=True, text=True, check=True).stdout
        if not cut:
            raise AssertionError(f"{fn} not found in voicetune-fresh.sh")
        out.append(cut)
    return "\n".join(out)


class Env:
    def __init__(self, tmp, push_seconds=0):
        self.root = Path(tmp)
        self.work = self.root / "work"
        self.run = self.work / "voicetune-fresh" / "run"
        self.publish = self.work / "voicetune-fresh" / "publish"
        self.jobs = self.root / "jobs"
        for d in (self.run, self.publish, self.jobs, self.work / "acked"):
            d.mkdir(parents=True, exist_ok=True)
        os.symlink(JOBS / "omnivoice_abort.py", self.jobs / "omnivoice_abort.py")
        stub = self.jobs / "worker-return.sh"
        stub.write_text(
            '#!/usr/bin/env bash\n'
            f'echo "start $$" >>"{self.root}/stub.log"\n'
            f'sleep {push_seconds}\n'
            f'echo done >>"{self.root}/stub.log"\n')
        stub.chmod(0o755)

    def checkpoint(self, step, finished=True):
        d = self.run / f"checkpoint-{step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.safetensors").write_bytes(b"w" * 1000)
        if finished:
            (d / "SHA256SUMS").write_text(f"abc  model.safetensors\n")
        return d

    def ack(self, step):
        (self.work / "acked" / f"checkpoint-{step}").touch()

    def bash(self, body, timeout=60, env=None):
        script = PRELUDE + (
            f'jobs_dir={self.jobs}; work={self.work}; run={self.run}; publish={self.publish}\n'
            f'scratch={self.work}/voicetune-fresh\n') + functions() + "\n" + body
        e = dict(os.environ, VI_WEIGHTS_FIRST="0")
        e.update(env or {})
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                              timeout=timeout, env=e)

    def names(self, d):
        return sorted(p.name for p in d.glob("checkpoint-*"))


class PruneTest(unittest.TestCase):
    def test_unacked_never_pruned_and_last_three_kept(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t)
            for s in (500, 1500, 2000, 2500, 3000, 3500, 4000):
                e.checkpoint(s)
            e.bash('publish_sync "$run" "$publish"')
            # home acked 500 and 2000 only; 1500 is un-acked; 1000/2500 are exempt anyway
            e.ack(500)
            e.ack(2000)
            r = e.bash('prune_checkpoints', env={"VI_KEEP_EXEMPT": "2500"})
            self.assertEqual(r.returncode, 0, r.stderr)
            left = e.names(e.run)
            self.assertNotIn("checkpoint-500", left)
            self.assertNotIn("checkpoint-2000", left)
            self.assertIn("checkpoint-1500", left)  # old but un-acked: kept
            self.assertIn("checkpoint-2500", left)  # exempt
            for s in (3000, 3500, 4000):  # the newest three
                self.assertIn(f"checkpoint-{s}", left)
            # the published hard links go with it, the un-acked one stays published
            self.assertEqual(e.names(e.publish), left)

    def test_acking_everything_leaves_newest_three_only(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t)
            for s in (500, 1000, 1500, 2000, 2500):
                e.checkpoint(s)
                e.ack(s)
            r = e.bash('prune_checkpoints', env={"VI_KEEP_EXEMPT": ""})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(e.names(e.run), ["checkpoint-1500", "checkpoint-2000", "checkpoint-2500"])

    def test_unfinished_checkpoint_does_not_count_and_repush_blocks(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t)
            for s in (500, 1000, 1500, 2000):
                e.checkpoint(s)
                e.ack(s)
            e.checkpoint(2500, finished=False)  # still being written
            (e.work / "repush").mkdir()
            (e.work / "repush" / "checkpoint-500").touch()  # home wants 500 again
            r = e.bash('prune_checkpoints', env={"VI_KEEP_EXEMPT": ""})
            self.assertEqual(r.returncode, 0, r.stderr)
            # 500 has a repair request; the rest are the newest three finished or not yet old
            self.assertEqual(e.names(e.run), sorted(f"checkpoint-{n}" for n in (500, 1000, 1500, 2000, 2500)))

    def test_default_exempts_listening_steps(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t)
            for s in (500, 1000, 1500, 2000, 2500, 3000):
                e.checkpoint(s)
                e.ack(s)
            e.bash('prune_checkpoints')
            self.assertEqual(e.names(e.run), sorted(f"checkpoint-{n}" for n in (1000, 2000, 2500, 3000)))

    def test_disk_check_warns_then_aborts(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t)
            e.checkpoint(500)  # 1000 bytes + manifest
            # 1000 B checkpoint; free 0.000002 GB = ~2147 B -> under 3x (warn), over 1.5x? 2147 >= 1500
            r = e.bash('disk_check', env={"VI_FREE_GB": "0.000002"})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("WARNING", r.stderr)
            r = e.bash('disk_check', env={"VI_FREE_GB": "0.0000009"})  # ~966 B < 1.5 x size
            self.assertEqual(r.returncode, 1)
            self.assertIn("worker disk low", r.stderr)
            r = e.bash('disk_check', env={"VI_FREE_GB": "50"})
            self.assertEqual(r.returncode, 0)


class AbortWhilePushingTest(unittest.TestCase):
    def test_abort_fires_while_slow_push_in_flight_and_push_is_stopped(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t, push_seconds=30)
            e.checkpoint(500)
            metrics = e.run / "style_metrics.jsonl"
            metrics.write_text(json.dumps({"micro_step": 10, "loss/ce": 3.0}) + "\n")
            (e.run / "collapse_guard.jsonl").touch()
            body = f'''
reason=
start=$(date +%s)
nan_written=0
while :; do
  push_bg
  if [ $(( $(date +%s) - start )) -ge 2 ] && [ "$nan_written" = 0 ]; then
    echo '{{"micro_step": 20, "loss/ce": NaN}}' >>"$run/style_metrics.jsonl"; nan_written=1
  fi
  reason=$(abort_reason "$run/style_metrics.jsonl" "$run/collapse_guard.jsonl" "$run/ft_config.json")
  if [ -n "$reason" ]; then
    push_running && echo "PUSH-IN-FLIGHT-AT-ABORT"
    echo "ABORT $(( $(date +%s) - start ))s: $reason"
    push_stop
    push_running && echo "PUSH-STILL-RUNNING" || echo "PUSH-STOPPED"
    break
  fi
  sleep 0.3
done
'''
            t0 = time.time()
            r = e.bash(body)
            took = time.time() - t0
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("PUSH-IN-FLIGHT-AT-ABORT", r.stdout)
            self.assertIn("ABORT", r.stdout)
            self.assertIn("PUSH-STOPPED", r.stdout)
            self.assertLess(took, 15, "the abort waited for the 30 s push")
            log = (e.root / "stub.log").read_text()
            self.assertIn("start", log)
            self.assertNotIn("done", log, "the stub push ran to the end instead of being killed")
            # the rsync stand-in (and its sleep) are gone too
            time.sleep(0.3)
            ps = subprocess.run(["pgrep", "-f", str(e.jobs / "worker-return.sh")],
                                capture_output=True, text=True)
            self.assertEqual(ps.stdout.strip(), "", "a stub push process was left behind")

    def test_only_one_push_in_flight_and_normal_end_waits(self):
        with tempfile.TemporaryDirectory() as t:
            e = Env(t, push_seconds=2)
            e.checkpoint(500)
            body = 'for i in 1 2 3 4 5; do push_bg; sleep 0.2; done; push_wait'
            r = e.bash(body)
            self.assertEqual(r.returncode, 0, r.stderr)
            log = (e.root / "stub.log").read_text().splitlines()
            self.assertEqual([l.split()[0] for l in log], ["start", "done"])

    def test_watchdog_uses_background_push(self):
        text = SCRIPT.read_text()
        loop = text[text.index("  while [ ! -s \"$rc_file\" ]; do"):text.index("  vi_progress_end train")]
        self.assertIn("push_bg", loop)
        self.assertNotIn("push_publish", loop)
        self.assertIn("push_stop", loop)  # abort path
        self.assertIn("disk_check", loop)
        self.assertIn("push_stop;", text[text.index("trap 'push_stop"):][:30])
        eta = text[text.index("eta_check() {"):text.index("rehearse_kill_resume() {")]
        self.assertIn("push_bg", eta)
        self.assertNotIn("push_publish", eta)


if __name__ == "__main__":
    unittest.main()
