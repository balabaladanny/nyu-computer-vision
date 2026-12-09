# Sound tracks of every clip (train and test), five byte ranges of each tar in parallel. CPU only, a few minutes per split.
for sp in train validation; do
  for k in 0 1 2 3 4; do SPLIT=$sp SHARD=$((k*12)) SHARD_END=$((k*12+12)) SHARDS=60 AUDIO=1 python transcode.py > t$k.log 2>&1 & done
  wait; tail -qn1 t*.log; ls ${sp}_audio | wc -l; du -sh ${sp}_audio
done
