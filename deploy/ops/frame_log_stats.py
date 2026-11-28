# -*- coding: utf-8 -*-
"""frame_log_stats.py — 拉板端 /var/lib/sp/m3/frame_log.tsv 并打印分段分位。

用途：改前/改后各拉一次，作为分段耗时基线（不要引用历史表——2026-10-22
踩过：第二十三轮记的 pre 3.66/e2e 46.88 与现场 1.426/44.56 差 2.6 倍）。

凭据只从环境读，永不落盘：
  set BOARD_HOST=<ip>&& set BOARD_PASS=<pw>&& python deploy/ops/frame_log_stats.py <tag>

输出：本地 work_dirs/prof/frame_log_<tag>.tsv + 每列 p50/p90/p99/max/mean。
"""
import io
import os
import sys

import paramiko

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                              line_buffering=True)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
REMOTE = "/var/lib/sp/m3/frame_log.tsv"


def fetch(tag):
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(os.environ["BOARD_HOST"], username="root",
                password=os.environ["BOARD_PASS"], timeout=15)
    sftp = cli.open_sftp()
    local = os.path.join(ROOT, "work_dirs", "prof", "frame_log_%s.tsv" % tag)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    sftp.get(REMOTE, local)
    sftp.close()
    cli.close()
    return local


def q(vals, f):
    v = sorted(vals)
    return v[min(len(v) - 1, int(f * len(v)))]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "cur"
    local = fetch(tag)
    rows, hdr = [], []
    with open(local) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) == len(hdr):
                rows.append(dict(zip(hdr, p)))
    print("fetched -> %s  rows=%d" % (os.path.relpath(local, ROOT), len(rows)))
    print("cols:", ",".join(hdr))
    for k in hdr:
        if not (k.endswith("_ms") or k in ("svc_ms", "e2e_ms")):
            continue
        try:
            vals = [float(r[k]) for r in rows]
        except (KeyError, ValueError):
            continue
        print("%-10s p50 %8.3f  p90 %8.3f  p99 %8.3f  max %8.3f  mean %8.3f"
              % (k, q(vals, .5), q(vals, .9), q(vals, .99), max(vals),
                 sum(vals) / len(vals)))


if __name__ == "__main__":
    main()
