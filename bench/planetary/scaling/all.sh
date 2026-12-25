#!/bin/bash
# every run of PLAN.md, one after another
cd "$(dirname "$0")/.."
while read -r n t k; do echo "== $n $t $k $(date +%H:%M:%S)"; scaling/bench.sh $n $t $k 2>&1; done <<'L'
16002194 pk 1
4001488 mm2 1
4001488 mm1 1
4001488 dm 1
1001028 pk 2
1001028 pk 3
1001028 mm2 2
1001028 mm2 3
1001028 mm1 2
1001028 mm1 3
1001028 dm 2
1001028 dm 3
4001488 pk 2
16002194 mm1 1
16002194 dm 1
16002194 mm2 1
L
echo finished
