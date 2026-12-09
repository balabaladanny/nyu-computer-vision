# Added for CS-GY 6643 Project 4: when a Jupyter session starts, launch the queued training at once
# (an idle GPU is shut down after 10-20 minutes). autorun.sh exits by itself on nodes without a GPU. Safe to delete.
import os, subprocess, time
try:
    import getpass
    U = os.environ.get('USER') or getpass.getuser()
    W = '/scratch/' + U + '/p4'
    if os.path.exists(W + '/autorun.sh'):
        with open(W + '/hook.log', 'a') as f:
            f.write('%s hook fired on %s job %s from %s\n' % (time.ctime(), os.uname().nodename, os.environ.get('SLURM_JOB_ID'), __file__ if '__file__' in dir() else '?'))
        subprocess.Popen('cd ' + W + ' && nohup bash autorun.sh >> autorun.log 2>&1 &', shell=True,
                         start_new_session=True, env=dict(os.environ, USER=U))
except Exception as e:
    try:
        open('/scratch/cl8806/p4/hook.log', 'a').write('hook error %r\n' % (e,))
    except Exception:
        pass
