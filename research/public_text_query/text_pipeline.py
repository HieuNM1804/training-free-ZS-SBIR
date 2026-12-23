"""Wait for the verified cache rebuild, then run all three official splits."""
from pathlib import Path
import json, os, psutil, subprocess, sys, time, traceback

P = Path('/kaggle/working/clip-rank')
S = P / 'public-text-query'
O = P / 'text-top1-full-v1'
O.mkdir(exist_ok=True)


def state(phase, **extra):
    value = dict(phase=phase, pid=os.getpid(), timestamp=time.time(), **extra)
    tmp = O / 'pipeline.tmp'
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(O / 'pipeline.json')
    print(json.dumps(value), flush=True)


def main(recovery_pid):
    state('waiting_for_cache', recovery_pid=recovery_pid)
    while True:
        cache = json.loads((P / 'runtime-recovery/session-recovery.json').read_text())
        if cache['phase'] == 'complete':
            break
        if cache['phase'] == 'failed':
            raise RuntimeError(cache)
        if not psutil.pid_exists(recovery_pid):
            raise RuntimeError('Recovery process is absent without complete artifacts')
        time.sleep(10)
    for group in [['sketchy_1', 'sketchy_2'], ['tuberlin']]:
        workers = []
        for gpu, split in enumerate(group):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2')
            with (O / (split + '.log')).open('w') as log:
                process = subprocess.Popen([sys.executable, '-u', str(S / 'text_top1_run.py'), split],
                    cwd=S, env=env, stdout=log, stderr=subprocess.STDOUT)
            workers.append(process)
        state('evaluating', splits=group, workers=[p.pid for p in workers])
        for process in workers:
            if process.wait():
                raise RuntimeError(f'Evaluation worker {process.pid} failed')
    state('complete', splits=['sketchy_1', 'sketchy_2', 'tuberlin'])


if __name__ == '__main__':
    try:
        main(int(sys.argv[1]))
    except Exception:
        state('failed', error=traceback.format_exc())
        raise
