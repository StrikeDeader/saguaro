#!/usr/bin/env bash
# tools/card_tests/lowmem_sim.sh - a small machine on a big one (mortar, 1.3.4; tested there 2026-12-06).
# usage: lowmem_sim.sh setup NAME RAM_GB VRAM_GB   the stock --setup under SAGUARO_SIM_RAM_GB / SAGUARO_SIM_VRAM_GB (log: out-NAME/setup.log)
#        lowmem_sim.sh run   NAME RAM_GB VRAM_GB   copy the written config to out-NAME/config.json first; serves it in lowmem.slice
#            (MemoryMax=RAM, swap 512M), a hipMalloc holder takes the card's VRAM above VRAM_GB, an 8K read + 500-token answer,
#            then a 4 GB "IDE" hog in the same slice + a second answer; prints peaks, oom events, give-back lines.
# Layout: $HOME/scratch/lowmem/{inst (a stock install), holder (hipcc lowmem_holder.cpp), ask.py (lowmem_ask.py)}.
# Beforehand: a CLAIM in /tmp/gpu-status, the production service stopped (start it again after); needs sudo -n.
# memory.peak of the slice is cumulative across runs: stop lowmem.slice between scenarios.
MODE=$1; shift
if [ "$MODE" = setup ]; then
  NAME=$1; RAM=$2; VRAM=$3; cd $HOME/scratch/lowmem/inst; mkdir -p $HOME/scratch/lowmem/out-$NAME
  SAGUARO_SIM_RAM_GB=$RAM SAGUARO_SIM_VRAM_GB=$VRAM timeout 100 ./saguaro.sh --setup --yes --plain --no-start --no-speed-calibration --models-dir $HOME/scratch/int134-setup-models > $HOME/scratch/lowmem/out-$NAME/setup.log 2>&1
  echo rc=$?
exit; fi
NAME=$1; RAM=$2; VRAM=$3; L=$HOME/scratch/lowmem; INST=$L/inst; OUT=$L/out-$NAME; PORT=8091; SL=/sys/fs/cgroup/lowmem.slice
cp $OUT/config.json $INST/saguaro-qwen4-35b-a3b-ud-q4_k_xl-hip.json
HOLD=$(python3 -c "print(max(0,16-$VRAM))")
if [ "$HOLD" != 0 ]; then nohup $L/holder $(python3 -c "print($HOLD-0.6)") >$OUT/holder.log 2>&1 & sleep 6; cat $OUT/holder.log; fi
sudo -n systemd-run -u lowmem-$NAME -p Slice=lowmem.slice -p User=ken -p LimitMEMLOCK=infinity -p WorkingDirectory=$INST \
  -p StandardOutput=file:$OUT/server.log -p StandardError=file:$OUT/server.log \
  $INST/.venv/bin/python $INST/saguaro.py --config $INST/saguaro-qwen4-35b-a3b-ud-q4_k_xl-hip.json --port $PORT >/dev/null
sudo -n systemctl set-property --runtime lowmem.slice MemoryMax=${RAM}G MemorySwapMax=512M MemoryHigh=infinity
for i in $(seq 1 120); do curl -fs localhost:$PORT/health >/dev/null 2>&1 && break; sleep 5; done
curl -fs localhost:$PORT/health >/dev/null && echo STARTED || echo NOT_STARTED
echo "limit $(cat $SL/memory.max) peak-after-load $(cat $SL/memory.peak) swap-peak $(cat $SL/memory.swap.peak)"
python3 $L/ask.py $PORT read8k $OUT
echo "peak $(cat $SL/memory.peak) cur $(cat $SL/memory.current) $(grep -E '^(anon|file) ' $SL/memory.stat|tr '\n' ' ')"
sudo -n systemd-run -u lowmem-$NAME-hog -p Slice=lowmem.slice -p User=ken python3 -c "
b=bytearray(4*2**30)
for i in range(0,len(b),4096): b[i]=1
import time; time.sleep(200)" >/dev/null
sleep 8; echo "hog in: cur $(cat $SL/memory.current) $(grep -E '^(anon|file) ' $SL/memory.stat|tr '\n' ' ') swap $(cat $SL/memory.swap.current)"
python3 $L/ask.py $PORT hog500 $OUT
echo "peak $(cat $SL/memory.peak) swap-peak $(cat $SL/memory.swap.peak)"; tr '\n' ' ' < $SL/memory.events; echo
echo "kernel oom lines: $(journalctl -k --since -10min --no-pager 2>/dev/null|grep -ci 'killed process\|oom-kill')"
echo "hog alive: $(systemctl is-active lowmem-$NAME-hog) server: $(systemctl is-active lowmem-$NAME)"
grep -i -E "gave back|give.?back|grew back" $OUT/server.log|tail -4|cut -c1-200
sudo -n systemctl stop lowmem-$NAME-hog lowmem-$NAME; pkill -x holder; sleep 3
