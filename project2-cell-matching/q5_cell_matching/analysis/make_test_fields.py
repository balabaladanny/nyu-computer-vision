"""All in-vivo images of a test mouse are crops of one field: find each crop's field and offset -> analysis/test_fields.pkl."""
import pickle
from p2 import data as D
from p2.fields import group_fields
D.find_data_root(); ids = D.test_ids()
G = group_fields({s: D.load_pair(D.region_dir(D.TEST_DIR, s))[0] for s in ids})
pickle.dump(G, open("analysis/test_fields.pkl", "wb")); print("wrote analysis/test_fields.pkl", len(G), "regions")
