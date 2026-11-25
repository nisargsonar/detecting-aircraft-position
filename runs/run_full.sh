#!/bin/zsh
# Full-dataset runs (Nov 24): wait for the train/val download, train ResNet-50 then DINOv2 (6 epochs each,
# 4 corners, ArcGIS + Bing + Google Earth + X-Plane), then evaluate every model on the whole test split once the
# test download has finished. Flight Simulator is the held-out renderer.
cd "${0:A:h}/.."
log() { echo "$(date '+%m-%d %H:%M') $*" >> runs/run_full.log; }

until grep -q "val_ges" data/download_full.log; do sleep 60; done
log "train/val download complete: $(grep -E '^[0-9].* (train|val)_' data/download_full.log | tr '\n' ' ')"

log "start full_resnet50"
caffeinate -i python3 -m corners.train --data full4 --out full_resnet50 --epochs 6 > runs/full_resnet50.log 2>&1
log "full_resnet50 exit $? : $(tail -1 runs/full_resnet50.log)"

log "start full_dinov2"
caffeinate -i python3 -m corners.train --data full4 --backbone dinov2_vits14 --out full_dinov2 --epochs 6 > runs/full_dinov2.log 2>&1
log "full_dinov2 exit $? : $(tail -1 runs/full_dinov2.log)"

until grep -q "^done" data/download_full.log; do sleep 60; done
log "test download complete"
for run in full_resnet50 full_dinov2 runA resnet50_bing dinov2_bing; do
  for t in full_bing full_xplane full_arcgis full_ges full_flsim; do
    caffeinate -i python3 -m corners.evaluate2 --run $run --test $t >> runs/full_eval.log 2>&1
    log "eval $run $t exit $? : $(grep 'IN_ODD n=' runs/full_eval.log | tail -1)"
  done
done
log "all done"
