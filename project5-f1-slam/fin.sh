# Seen tracks, final run: the sound model retrained on every labelled clip, then four heads trained on every train
# clip and decoded on the test clips with the mean of their own speed and the sound speed -> pred_valmix.csv.
FINAL=1 python audio_speed.py 2>&1 | grep -v Warn
FINAL=1 N_MODELS=4 DIAG=mix,aud BIN=10 ASPEED=$PWD/aspeed.pkl python loc_head.py 2>&1 | grep -v "Warn\|step"
