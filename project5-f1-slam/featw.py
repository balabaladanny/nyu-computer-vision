"""features.py with the backbone weights of ftw.py (ft.pt here or in an attached notebook output). Same env and outputs."""
import glob, timm, torch, features

make = timm.create_model


def trained(*a, **k):
    m = make(*a, **k)
    print(m.load_state_dict(torch.load((glob.glob('ft.pt') + glob.glob('/kaggle/input/**/ft.pt', recursive=True))[0], map_location='cpu')))
    return m


timm.create_model = trained
features.main()
