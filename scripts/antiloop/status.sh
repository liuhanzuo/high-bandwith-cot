#!/usr/bin/env bash
# Progress of an anti-loop rollout run. Usage: status.sh RUN [SERVER_NAMES comma-separated]
RUN=$1; NAMES=${2:-}
R=/jfs/liuhanzuo/cot-research/antiloop/rollouts/$RUN; L=/jfs/liuhanzuo/cot-research/antiloop/logs; S=/jfs/liuhanzuo/cot-research/swe/serve
echo "finished (RESULT.json): $(ls $R/*/RESULT.json 2>/dev/null | wc -l)   infra errors pending: $(ls $R/*/INFRA_ERROR.json 2>/dev/null | wc -l)"
echo "validated: $(ls /jfs/liuhanzuo/cot-research/antiloop/validation | wc -l)   invalid: $(grep -l '"valid": false' /jfs/liuhanzuo/cot-research/antiloop/validation/*.json 2>/dev/null | wc -l)   SIFs: $(ls /jfs/liuhanzuo/cot-research/antiloop/sif/*.sif 2>/dev/null | wc -l)"
echo "local images: $(ls -d /scratch/gym/img/*/ 2>/dev/null | grep -v build-temp | wc -l)   /scratch free: $(df -BG --output=avail /scratch | tail -1)"
echo "prefetch log:"; tail -3 $L/prefetch_$RUN.log 2>/dev/null
echo "agent log:"; tail -3 $L/drive_$RUN.log 2>/dev/null
for n in ${NAMES//,/ }; do
  u=$(python3 -c "import json;print(json.load(open('$S/$n/READY.json'))['url'])" 2>/dev/null)
  echo "server $n: ${u:-not ready} $( [ -n "$u" ] && curl -s --max-time 5 $u | head -c 160)"
done
[ -f $R/SUMMARY.json ] && cat $R/SUMMARY.json
