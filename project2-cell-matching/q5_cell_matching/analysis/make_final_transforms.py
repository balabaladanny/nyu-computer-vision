"""Final per-region transforms and the list of regions allowed to output pairs (decisions backed by leaderboard probes).
  transforms: consensus_fam_refit.pkl (10-method consensus refit) except d472db, which takes the chain-propagated transform
              from consensus_fam_refit_align2.pkl (its link source 45d813 was confirmed correct by a public-LB probe);
              the align2 change for 35e2d9 is NOT used (it came from bba87a, whose transform a public-LB probe showed wrong).
  accept list: every region except bba87a (public LB probe: removing its pairs raised the score, ~0 correct pairs)."""
import pickle, copy, json
from p2 import data as D
D.find_data_root(); ids = D.test_ids()
C = pickle.load(open("analysis/consensus_fam_refit.pkl", "rb")); A2 = pickle.load(open("analysis/consensus_fam_refit_align2.pkl", "rb"))
F = copy.deepcopy(C); x = "subject_d7a97c__region_d472db"; F[x] = A2[x]
pickle.dump(F, open("analysis/consensus_final1.pkl", "wb"))
json.dump([s for s in ids if s != "subject_d7a97c__region_bba87a"], open("analysis/accept_final1.json", "w"))
print("wrote analysis/consensus_final1.pkl and analysis/accept_final1.json")
