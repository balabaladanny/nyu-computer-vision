# Turn the Kaggle notebook (pulled with the Kaggle CLI) into a script whose backbone, paths and epochs come from P4_* variables.
import json, os
nb = json.load(open('nb/notebook9b220c38aa.ipynb'))
s = '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
R = [("BACKBONE = 'dinolfull'", "BACKBONE = os.environ['P4_BACKBONE']"),
     ("FOLD, K, TAU, BS, SEED = 0, 300, 1.0, 16, 0", "FOLD, K, TAU, BS, SEED = 0, 300, 1.0, int(os.environ.get('P4_BS', 16)), int(os.environ.get('P4_SEED', 0))"),
     ("if CONTRAST: CFG['epochs'] = CFG['epochs'] // 2", "TAG += os.environ.get('P4_SUFFIX', '')\nCFG['epochs'] = int(os.environ['P4_EPOCHS'])"),
     ("ROOT = os.path.dirname(sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))[0])", "ROOT = os.environ['P4_ROOT']"),
     ("OUT = '/kaggle/working'", "OUT = os.environ['P4_OUT']"),
     ("num_workers=4", "num_workers=10"),
     # optional higher input resolution (P4_SIZE): street signs and shop fronts are unreadable at 336 px
     ("t00 = time.time()\n", "if os.environ.get('P4_SIZE'): CFG['size'] = int(os.environ['P4_SIZE'])\nt00 = time.time()\n"),
     ("o = self.net(pixel_values=x)", "o = self.net(pixel_values=x, **({'interpolate_pos_encoding': True} if BACKBONE.startswith('sclip') and S != 336 else {}))")]
# fine cells (2000 cells, 250 m smoothing) next to the 300 coarse ones: the coarse head with 1 km smoothing only teaches "about the right neighbourhood"
K2, T2 = 2000, 0.25
R += [("        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n",
       "        self.cell, self.bor, self.reg = nn.Linear(1024, K), nn.Linear(1024, 5), nn.Linear(1024, 2)\n"
       f"        self.cell2 = nn.Linear(1024, {K2})\n"),
      ("XYt, YBt, CELLDt, CENt = ",
       f"km2 = KMeans({K2}, n_init=1, random_state=FOLD).fit(XY[tr]); CEN2 = km2.cluster_centers_.astype(np.float32)\n"
       f"SOFT2 = torch.tensor(np.exp(-np.linalg.norm(XY[:, None] - CEN2[None], axis=-1) / {T2}), dtype=torch.float32)\n"
       "SOFT2 = (SOFT2 / SOFT2.sum(1, keepdim=True)).cuda(); CEN2t = torch.tensor(CEN2).cuda()\n"
       "XYt, YBt, CELLDt, CENt = "),
      ("    loss = l_cell + l_reg + l_bor + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n",
       "    l_fine = -(SOFT2[idx] * head.cell2(z.float()).log_softmax(1)).sum(1).mean()\n"
       "    loss = l_cell + l_reg + l_bor + l_fine + (CONTRAST * contrast(z, idx) if CONTRAST else 0)\n"),
      ("    HIST.append(row)\n",
       "    with torch.inference_mode(): C2 = head.cell2(Z).float()\n"
       "    p2 = C2.softmax(1); row['fine_argmax'] = metrics(CEN2[p2.argmax(1).cpu().numpy()], pb, va)['score']\n"
       "    row['fine_hedge'] = metrics(CEN2[torch.cat([(p2[i_:i_ + 256] @ torch.cdist(CEN2t, CEN2t)).argmin(1) for i_ in range(0, len(p2), 256)]).cpu().numpy()], pb, va)['score']\n"
       "    print('    fine head: argmax %.4f hedge %.4f' % (row['fine_argmax'], row['fine_hedge']), flush=True)\n"
       "    HIST.append(row)\n")]
# a third backbone trained end to end: SigLIP2 ViT-L/16 at 384 px (same token count as the other two), with gradient checkpointing
R += [("elif BACKBONE == 'siglip':", "elif BACKBONE.startswith('siglip'):"),
      ("or BACKBONE == 'siglip':", "or BACKBONE.startswith('siglip'):"),
      ("self.net = AutoModel.from_pretrained(CFG['hf']).vision_model\n",
       "_m = AutoModel.from_pretrained(CFG['hf'])\n            if CFG.get('ckpt'): _m.gradient_checkpointing_enable()\n            self.net = _m.vision_model\n"),
      ("siglip=dict(", "siglipfull=dict(hf='google/siglip2-large-patch16-384', size=384, lr=2e-5, decay=0.9, train_from=0, epochs=10, norm='half', ckpt=True),\n           siglip=dict(")]
# final models (suffix contains _full): train on every labelled location; the validation numbers printed are then in-sample
R += [("tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n",
       "tr, va = list(KFold(5, shuffle=True, random_state=0).split(np.arange(nt)))[FOLD]\n"
       "if '_full' in os.environ.get('P4_SUFFIX', ''): tr = np.arange(nt); print('FULL DATA: training on all', nt, 'locations', flush=True)\n")]
# central-crop inference of a finished model (P4_INFER = its tag, P4_CROP = side fraction): no training, only the outputs
R += [("S = CFG['size']\n", "S = CFG['size']\nCROPV = float(os.environ.get('P4_CROP') or 1); INFER = os.environ.get('P4_INFER') or ''\n"),
      ("            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))\n",
       "            if not self.aug and CROPV < 1:\n"
       "                w = im.size[0]; s_ = int(w * CROPV); o_ = (w - s_) // 2; im = im.crop((o_, o_, o_ + s_, o_ + s_))\n"
       "            out.append(torch.from_numpy(np.asarray(im.resize((S, S), Image.BICUBIC)).copy()).permute(2, 0, 1))\n"),
      ("HIST, best = [], (-1, None)\n",
       "HIST, best = [], (-1, None)\n"
       "if INFER:\n"
       "    ck = torch.load(f'{OUT}/p4_ft_{INFER}_f{FOLD}.pt', weights_only=False)\n"
       "    enc.load_state_dict({k: v.float() for k, v in ck['enc'].items()}); head.load_state_dict(ck['head']); assert np.abs(ck['cen'] - CEN).max() < 1e-3\n"
       "    EPOCHS = 0; print('inference only:', INFER, '| central crop', CROPV, flush=True)\n"),
      ("print('best', best, '| training %.1f min' % ((time.time() - t00) / 60))",
       "if best[1] is None:\n"
       "    C, B, R, Z = predict('train', train.sample_id.values[va]); best = (0.0, 'hedge', 0)\n"
       "    print('val hedge score with this crop: %.4f' % metrics(decode(C, B, R)[0]['hedge'], decode(C, B, R)[1], va)['score'], flush=True)\n"
       "    torch.save({'enc': {k: v.half() for k, v in enc.state_dict().items()}, 'head': head.state_dict(), 'cen': CEN, 'cfg': CFG}, f'{OUT}/p4_ft_{TAG}_f{FOLD}.pt')\n"
       "    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_val.npz', C=C.cpu().numpy().astype(np.float16), B=B.cpu().numpy().astype(np.float16), R=R.cpu().numpy(), Z=Z.cpu().numpy().astype(np.float16), va=va)\n"
       "print('best', best, '| training %.1f min' % ((time.time() - t00) / 60))")]
for a, b in R:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
s += "\n\nwith torch.inference_mode():\n    np.savez_compressed(f'{OUT}/p4_ft_{TAG}_f{FOLD}_fine.npz', CEN2=CEN2, CEN=km.cluster_centers_.astype(np.float32), C2v=head.cell2(Z).float().cpu().numpy().astype(np.float16), C2t=head.cell2(Zte).float().cpu().numpy().astype(np.float16))\n"
open(os.environ.get('P4_PATCH_OUT', 'p4_ft.py'), 'w').write(s)
print('p4_ft.py written', len(s))
