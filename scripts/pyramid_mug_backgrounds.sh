#!/bin/bash
# Run on the e-INFRA JupyterHub (vips with OpenSlide). Pyramidal TIFF backgrounds for the 4 MUG test slides, from SVS level 1
# (0.48518 um/px, same extent as the CLI class maps and the GT tile masks).
# The SVS have only 3 levels (1/4/16), which makes xOpat slow to open them.
SRC=/mnt/data/MUG/mixed/tissue_classification
OUT=/mnt/projects/tissue_classification/inference_demo/mug_test/xopat/backgrounds
mkdir -p "$OUT"
for s in "61 Follikuläres Schilddrüsenkarzinom" "31 Colitis ulcerosa" "74 Verruca vulgaris" "78 Naevuszell-Naevus"; do
  [ -f "$OUT/$s.tiff" ] && continue
  echo "start $s $(date +%T)"
  if vips tiffsave "$SRC/$s.svs[level=1,rgb]" "$OUT/$s.part.tiff" --tile --tile-width 512 --tile-height 512 \
       --pyramid --compression jpeg --Q 90 --bigtiff --depth onetile --xres 2061.09 --yres 2061.09; then
    mv "$OUT/$s.part.tiff" "$OUT/$s.tiff"; echo "ok $s $(date +%T) $(du -h "$OUT/$s.tiff" | cut -f1)"
  else echo "FAIL $s"; fi
done
echo DONE
