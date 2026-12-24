#!/bin/bash
# Two level-9 runs with Liquitex-like ink properties: Marangoni case (drop sigma 4 mN/m lower
# than the film) and a control (equal sigma)
export OMP_NUM_THREADS=2
cd "$(dirname "$0")"
for c in "marangoni 0.039 0.043" "control 0.043 0.043"; do
  set -- $c
  mkdir -p run-$1 && cd run-$1
  ../impact 9 $2 $3 25 0.0015 > log.txt 2>&1
  cd ..
done
echo ALL DONE
