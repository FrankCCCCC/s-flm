#!/bin/bash
# What every job of sweep.py runs: the first task of jobs/tasks.txt (priority order) that has work left and that no
# job is running, then the next one, until none is left. A task is a line "<job> <script> <test: work left?>"; it logs
# to logs/<job>.log, and a log written in the last 30 min means that its run is being worked on.
EXP=$(dirname "$(readlink -f "$0")"); ME=$HOSTNAME.$$
declare -A tried
sleep $((RANDOM % 20))
while :; do
  picked=
  while read -r job script todo; do
    [ -z "${tried[$script]}" ] && eval "$todo" || continue
    log=$EXP/logs/$job.log; lock=$EXP/locks/$job
    [ -z "$(find $log -mmin -30 2> /dev/null)" ] || continue
    [ -z "$(find $lock -maxdepth 0 -mmin +30 2> /dev/null)" ] || rm -rf $lock   # left by a preempted job
    mkdir -p $EXP/locks; mkdir $lock 2> /dev/null && touch $lock/$ME && sleep 5 && [ "$(ls $lock)" = $ME ] || continue
    picked=1; tried[$script]=1
    echo "$(date '+%F %T') $ME $script" >> $EXP/logs/worker.log
    (while touch $log; do sleep 300; done) & beat=$!
    bash $EXP/jobs/tasks/$script >> $log 2>&1 < /dev/null; rc=$?
    echo "$(date '+%F %T') $ME $script exit $rc" >> $EXP/logs/worker.log
    kill $beat; wait $beat 2> /dev/null; touch -d '1 hour ago' $log; rm -rf $lock   # the run is free again
    break
  done < $EXP/jobs/tasks.txt
  [ -n "$picked" ] || break
done
