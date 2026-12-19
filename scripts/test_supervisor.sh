#!/bin/bash
audiobench daemon start &
CLI_PID=$!
echo "CLI PID: $CLI_PID"
sleep 20
DPID=$(cat /tmp/audiobench-daemon.pid)
echo "Daemon PID: $DPID"
kill -9 $DPID
sleep 2
sqlite3 data/journal.db "SELECT name, state, restart_count, last_exit_code FROM managed_processes WHERE name='daemon';"
sqlite3 data/journal.db "SELECT ts, level, event_type, message FROM system_events WHERE subsystem='supervisor' ORDER BY ts DESC LIMIT 5;"
kill -9 $CLI_PID
