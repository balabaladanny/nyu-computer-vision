# Per-frame outputs of the head on val_seen (frames_val_seenmix0.csv: position, head speed, sound speed), to try span decodes offline.
export BIN=10 N_MODELS=2 DIAG=mix ASPEED=$(find /kaggle/input -name aspeed.pkl | head -1)
timeout 1500 python loc_head.py 2>&1 | grep -v "Warn\|step\|scaler"
gzip -k frames_val_seenmix0.csv; ls -la frames*
