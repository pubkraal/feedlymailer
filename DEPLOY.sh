#!/bin/sh
# /usr/local/etc/rc.d/feed_digest
# FreeBSD rc(8) service — runs the digest on a schedule via cron.
# This file is provided for reference; the simplest deployment is a cron job.

# ── Schedule ─────────────────────────────────────────────────────────────────
#
# Every run ingests. Only a run inside the emission window emails, so the
# schedule is safe to make frequent: see schedule.should_emit().
#
#   04:00–08:00 UTC   the digest goes out, once per calendar day
#   any other run     ingests, stores and stays silent
#   >26h of silence   the next run emails regardless of the window (recovery)
#
# Run `crontab -e` as the service user and add ONE line:
#
#   # UTC. Ingest 6x/day; the 04:00 run normally emits, 08:00 recovers a failure.
#   0 0,4,8,12,16,20 * * * /usr/local/bin/python3 /opt/feed-digest/digest.py >> /var/log/feed-digest.log 2>&1
#
# The window is UTC, so the crontab must be too. Confirm the host clock is UTC
# (`date -u`), or set `CRON_TZ=UTC` at the top of the crontab if your cron
# honours it. On a host set to Europe/Amsterdam the 04:00 entry lands two hours
# outside the window in summer, leaving every digest to the recovery path — it
# still arrives, a run late, which is exactly the kind of silent drift worth
# checking once after install.
#
# periodic(8) is NOT suitable: its daily run fires once, around 03:00 local,
# which lands outside the window and reduces every emission to a recovery.

# ── Installation steps ───────────────────────────────────────────────────────
#
#   pkg install python311 py311-pip      # 3.11 or newer
#   mkdir -p /opt/feed-digest
#   cp *.py requirements.txt /opt/feed-digest/
#   cp config.yaml.example /opt/feed-digest/config.yaml
#   # Edit config.yaml with your credentials
#   cd /opt/feed-digest && pip install -r requirements.txt
#   # Test run — ingests, and emails only if the window allows:
#   python3 /opt/feed-digest/digest.py
#
# state.db is created and migrated on first run. It holds every article
# citation permanently; do not delete it to "reset" the digest.
#
# ── Inspecting what was ingested ─────────────────────────────────────────────
#
#   python3 /opt/feed-digest/kb.py articles --since 7d
#
# ── Log rotation (/etc/newsyslog.conf.d/feed-digest.conf) ────────────────────
#
#   /var/log/feed-digest.log    644  7  1024  *  JC
