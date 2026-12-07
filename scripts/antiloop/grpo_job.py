"""GPU side of GRPO (2026-12-07): one N-GPU cluster job that alternates serving the policy and training it.

For each step k of PLAN.json (resumable: finished phases are skipped):
  1. rollout phase (unless every controller already wrote sNNN/ROLLOUTS_DONE.<part>.json): one AR block_server.py per
     GPU (scripts/jobs/swe_server.sh, names PLAN.servers, ports 8720+i, server sampling defaults T 0.7 / top-k 20 /
     top-p 0.8 as in the DPO rounds) serving v(k) = base_lora [+ ckpt/v<k>/lora]; once all are READY, STATE.json =
     {step, phase: rollout, lora}. The rollout controllers (grpo_rollouts.py on the sandbox dev boxes) wait for exactly
     that. A server that dies is restarted (at most 3 times per step). When every part is done: STOP to the servers.
  2. train phase (unless ckpt/v<k+1>/DONE exists): torchrun grpo_train.py on all GPUs -> ckpt/v<k+1>.
Ends after the last step (STATE phase done), on a training failure (FAILED.json), or when <grpo dir>/STOP_JOB appears
(checked between phases). Log: <grpo dir>/job.log (stdout of the job).
Usage (job command): grpo_job.py --plan /jfs/liuhanzuo/cot-research/antiloop/grpo/<run>/PLAN.json [--parts 2]
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVE = Path('/jfs/liuhanzuo/cot-research/swe/serve')
PY = '/jfs/liuhanzuo/venvs/a3/bin/python'


def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), *a, flush=True)


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1) + '\n')
    tmp.replace(path)


class Servers:
    def __init__(self, plan, step, lora):
        self.plan, self.step, self.lora = plan, step, lora
        self.procs, self.restarts = {}, 0

    def start(self, i):
        name = self.plan['servers'][i]
        for f in ('READY.json', 'STOP', 'FATAL.json'):        # a READY.json of an earlier start must not count
            (SERVE/name/f).unlink(missing_ok=True)
        cmd = ['bash', str(REPO/'scripts/jobs/swe_server.sh'), name, 'ar', '--port', str(8720 + i), '--lora', self.lora,
               '--seed', str(1000 * self.step + i)]
        self.procs[i] = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)), start_new_session=True,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log(f'server {name} on GPU {i} started (pid {self.procs[i].pid})')

    def ready(self, i):
        f = SERVE/self.plan['servers'][i]/'READY.json'
        try:
            return f.exists() and json.loads(f.read_text())['args'].get('lora') == self.lora
        except (ValueError, KeyError):
            return False

    def check(self):
        """restart dead servers; False once the restart budget is used up"""
        for i, p in self.procs.items():
            if p.poll() is not None:
                name = self.plan['servers'][i]
                log(f'server {name} exited with {p.returncode}: {tail(SERVE/name/"server.log")}')
                if self.restarts >= 3:
                    return False
                self.restarts += 1
                self.start(i)
        return True

    def stop(self):
        for i in self.procs:
            (SERVE/self.plan['servers'][i]/'STOP').touch()
        t0 = time.time()
        while any(p.poll() is None for p in self.procs.values()) and time.time() - t0 < 600:
            time.sleep(5)
        for p in self.procs.values():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        log('servers stopped')


def tail(path, n=300):
    try:
        return path.read_text()[-n:].replace('\n', ' | ')
    except OSError:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True); ap.add_argument('--parts', type=int, default=2)
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    gd = Path(plan['grpo_dir'])
    gpus = len(plan['servers'])
    log(f"GRPO job {plan['run']}: {len(plan['steps'])} steps, G={plan['G']}, {gpus} GPUs")
    for k in range(len(plan['steps'])):
        sd, ck, nxt = gd/f's{k:03d}', gd/'ckpt'/f'v{k}', gd/'ckpt'/f'v{k + 1}'
        if (nxt/'DONE').exists():
            continue
        if (gd/'STOP_JOB').exists():
            log('STOP_JOB found; exiting'); write_json(gd/'STATE.json', dict(step=k, phase='stopped')); return
        lora = ','.join(plan['base_lora'] + ([str(ck/'lora')] if k > 0 else []))
        done = lambda: all((sd/f'ROLLOUTS_DONE.{p}.json').exists() for p in range(args.parts))
        if not done():
            sd.mkdir(parents=True, exist_ok=True)
            write_json(gd/'STATE.json', dict(step=k, phase='loading', lora=lora, time=time.time()))
            srv = Servers(plan, k, lora)
            for i in range(gpus):
                srv.start(i)
            t0 = time.time()
            while not all(srv.ready(i) for i in range(gpus)):
                if not srv.check():
                    raise SystemExit('servers keep dying while loading')
                time.sleep(10)
            log(f'step {k}: all servers ready after {time.time() - t0:.0f}s (lora {lora})')
            write_json(gd/'STATE.json', dict(step=k, phase='rollout', lora=lora, time=time.time()))
            while not done():
                if not srv.check():
                    log('servers keep dying; stopping'); srv.stop()
                    write_json(gd/'FAILED.json', dict(step=k, phase='rollout', error='servers keep dying')); return
                time.sleep(30)
            log(f'step {k}: rollouts done after {time.time() - t0:.0f}s')
            srv.stop()
        write_json(gd/'STATE.json', dict(step=k, phase='train', lora=lora, time=time.time()))
        t0 = time.time()
        cmd = [PY, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}',
               str(REPO/'scripts/antiloop/grpo_train.py'), '--plan', args.plan, '--step', str(k), '--out', str(nxt)]
        if k > 0:
            cmd += ['--prev', str(ck)]
        with open(gd/f'train_s{k:03d}.log', 'w') as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (nxt/'DONE').exists():
            log(f'step {k}: training failed (exit {rc}): {tail(gd/f"train_s{k:03d}.log", 1500)}')
            write_json(gd/'FAILED.json', dict(step=k, phase='train', exit=rc)); sys.exit(1)
        log(f'step {k}: trained in {time.time() - t0:.0f}s: {(nxt/"DONE").read_text().strip()}')
    write_json(gd/'STATE.json', dict(step=len(plan['steps']), phase='done', time=time.time()))
    log('plan finished')


if __name__ == '__main__':
    main()
