#!/usr/bin/env bash
# minram2.sh TAG CONFIG VRAM CTX NSENT HEADROOM MEM... : descending MemoryMax sweep at --max-context CTX with a NSENT-sentence needle read, stops at first failure
TAG=$1; CFG0=$2; VRAM=$3; CTX=$4; NS=$5; HR=$6; shift 6; L=$HOME/scratch/lowmem; INST=$L/inst; PORT=8097; SL=/sys/fs/cgroup/lowmem.slice; OUT=$L/out-min2-$TAG-$CTX; mkdir -p $OUT
if [ -n "$(sed -n '/CLAIM/p' /tmp/gpu-status|grep -v claude-lowmem)" ] || ss -ltn|grep -qE ":809[0-9] "; then echo "BUSY: card in use by someone else"; exit 9; fi
echo "CLAIM claude-lowmem: min-RAM $TAG ctx $CTX :8097 $(date)" >> /tmp/gpu-status
WAS=$(systemctl is-active saguaro); [ "$WAS" = active ] && sudo -n systemctl stop saguaro; sleep 4
python3 - $CFG0 $OUT/config.json $CTX $HR <<P
import json,sys;c=json.load(open(sys.argv[1]));a=c["args"]
def setv(k,v):
    if k in a: a[a.index(k)+1]=str(v)
    else: a.extend([k,str(v)])
setv("--resident-budget-gib","0.01"); setv("--max-context",sys.argv[3])
if sys.argv[4]!="-": c.setdefault("env",{})["SAGUARO_RESIDENT_HEADROOM_GIB"]=sys.argv[4]
json.dump(c,open(sys.argv[2],"w"))
P
HOLD=$(python3 -c "print(max(0,16-$VRAM))")
[ "$HOLD" != 0 ] && { nohup $L/holder $(python3 -c "print($HOLD-0.6)") >$OUT/holder.log 2>&1 & sleep 6; }
cp $OUT/config.json $INST/min-run.json
for M in "$@"; do
  echo "=== $TAG ctx=$CTX headroom=$HR MemoryMax=${M}G"
  sudo -n sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
  sudo -n systemctl set-property --runtime lowmem.slice MemoryMax=${M}G MemorySwapMax=512M MemoryHigh=infinity 2>/dev/null
  sudo -n systemd-run -u lowmem-min -p Slice=lowmem.slice -p User=ken -p LimitMEMLOCK=infinity -p WorkingDirectory=$INST -p StandardOutput=file:$OUT/server-$M.log -p StandardError=file:$OUT/server-$M.log $INST/.venv/bin/python $INST/saguaro.py --config $INST/min-run.json --port $PORT >/dev/null
  ok=0; for i in $(seq 1 400); do systemctl is-active lowmem-min >/dev/null || break; curl -fs localhost:$PORT/health >/dev/null 2>&1 && python3 $L/ask3.py $PORT warm 0 5 >$OUT/warm.txt 2>&1 && ! grep -q ERROR $OUT/warm.txt && { ok=1; break; }; sleep 3; done
  echo "started=$ok anon=$(grep '^anon ' $SL/memory.stat|cut -d' ' -f2) $(tr '\n' ' ' < $SL/memory.events)"
  if [ $ok = 1 ]; then
    python3 $L/ask3.py $PORT read-$NS $NS 200
    echo "after read: anon=$(grep '^anon ' $SL/memory.stat|cut -d' ' -f2) peak=$(cat $SL/memory.peak) swap-peak=$(cat $SL/memory.swap.peak)"
    python3 $L/ask3.py $PORT answer 0 200
    sudo -n systemd-run -u lowmem-min-hog -p Slice=lowmem.slice -p User=ken python3 -c "
b=bytearray(2**30)
for i in range(0,len(b),4096): b[i]=1
import time; time.sleep(100)" >/dev/null; sleep 5
    python3 $L/ask3.py $PORT hog-answer 0 200
    echo "hog: anon=$(grep '^anon ' $SL/memory.stat|cut -d' ' -f2) events: $(tr '\n' ' ' < $SL/memory.events) server=$(systemctl is-active lowmem-min)"
  else tail -3 $OUT/server-$M.log|cut -c1-200; fi
  grep -i -E "pinned|staging|k/v|kv |headroom|resident|reserve|host" $OUT/server-$M.log|head -10|cut -c1-230
  sudo -n systemctl stop lowmem-min-hog lowmem-min 2>/dev/null; sleep 3; sudo -n systemctl stop lowmem.slice; sudo -n systemctl reset-failed 2>/dev/null
  [ $ok = 1 ] || { echo "FIRST FAILURE at ${M}G"; break; }
done
pkill -x holder; sed -i '/CLAIM claude-lowmem/d' /tmp/gpu-status
[ "$WAS" = active ] && sudo -n systemctl start saguaro
