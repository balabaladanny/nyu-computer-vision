"""Pack local .py files and shell commands into a one-off Kaggle notebook.
Usage: python make_nb.py out.ipynb file1.py file2.py -- "cmd one" "cmd two"   (files are written with %%writefile)"""
import json, sys

args = sys.argv[2:]
files, cmds = args[:args.index('--')], args[args.index('--') + 1:]
cells = [f'%%writefile {f}\n' + open(f).read() for f in files] + ['!' + c for c in cmds]
json.dump(dict(cells=[dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=c) for c in cells],
               metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
               nbformat=4, nbformat_minor=5), open(sys.argv[1], 'w'))
