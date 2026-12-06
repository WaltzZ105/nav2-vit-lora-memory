"""Publish the completed navigation evaluations as a Markdown table on GitHub."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from common import write_json

HERE = Path(__file__).resolve().parent
WEB = 'https://github.com/WaltzZ105/nav2-vit-lora-memory'
HTTPS = WEB + '.git'
SSH = 'git@github.com:WaltzZ105/nav2-vit-lora-memory.git'
BRANCH = 'results'


def git(cwd, *args):
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never',
               GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=8')
    return subprocess.run(['git', *args], cwd=cwd, env=env, capture_output=True,
                          text=True, check=True, timeout=25).stdout.strip()


def build_table(run, run_id):
    protocol = json.loads((run/'schedule.json').read_text())['protocol']
    scores = []
    for path in sorted(run.glob('eval-*/summary.json')):
        match = re.fullmatch(r'eval-(\d+)', path.parent.name)
        if not match:
            continue
        summary = json.loads(path.read_text())
        step = int(match[1])
        n, wins = summary['episodes'], summary['successes']
        sr, spl = summary['sr'], summary['spl']
        if (not summary['trace_verified'] or not summary['enabled'] or n != protocol['limit']
                or summary['execution_horizon'] != protocol['horizon']
                or summary['primitive_action_budget'] != protocol['action_budget']
                or Path(summary['joint']) != run/'train'/f'step-{step:06d}'/'model.pt'
                or n <= 0 or not 0 <= wins <= n or not math.isclose(sr,wins/n)
                or not 0 <= spl <= 1):
            raise ValueError('Invalid evaluation summary')
        scores.append((step, wins, n, sr, spl))
    if not scores:
        return ''
    scores.sort()
    best = max(scores, key=lambda row: row[3])
    lines = [f'# NAV2 · R2R val_unseen · {protocol["limit"]} episodes',
             '', f'Run `{run_id}` · {protocol["horizon"]} actions per prediction · '
             f'{protocol["action_budget"]} action limit', '',
             f'**Last** {scores[-1][0]:,} steps ({scores[-1][3]:.2%} SR) · '
             f'**Best** {best[0]:,} steps ({best[3]:.2%} SR)', '',
             '| Step | Successes / episodes | SR | SPL |', '|---:|---:|---:|---:|']
    lines.extend(f'| {step} | {wins}/{n} | {sr:.2%} | {spl:.2%} |'
                 for step,wins,n,sr,spl in scores)
    return '\n'.join(lines)+'\n'


def push_table(remote, filename, table):
    with tempfile.TemporaryDirectory(prefix='nav2-metrics-') as temp:
        cwd = Path(temp)
        git(cwd,'clone','--quiet','--depth','1','--single-branch','--branch',BRANCH,remote,'.')
        page = cwd/filename
        if page.exists():
            old = page.read_text()
            if old == table:
                return
            old_rows = {line for line in old.splitlines() if re.match(r'^\| \d',line)}
            if not old_rows.issubset(table.splitlines()):
                raise ValueError('Remote report contains other or newer results')
        page.write_text(table)
        git(cwd,'add','--',filename)
        git(cwd,'-c','user.name=NAV2 metrics','-c','user.email=nav2-metrics@users.noreply.github.com',
            'commit','-qm','Update closed-loop evaluation metrics')
        git(cwd,'push','--quiet','origin',f'HEAD:refs/heads/{BRANCH}')


def sync(run):
    run = run.resolve()
    try:
        with (run/'metrics.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state_path = run/'github-metrics.json'
            state = json.loads(state_path.read_text()) if state_path.exists() else {'id':uuid.uuid4().hex}
            if not re.fullmatch('[0-9a-f]{32}',state['id']):
                raise ValueError('Invalid local report ID')
            write_json(state_path,state)
            table = build_table(run,state['id'])
            if not table:
                return True
            digest = hashlib.sha256(table.encode()).hexdigest()
            if digest == state.get('uploaded_sha256'):
                return True
            limit = json.loads((run/'schedule.json').read_text())['protocol']['limit']
            filename = f'val{limit}-{state["id"]}.md'
            # Accept SSH from an SSH checkout, otherwise use the normal Git HTTPS credential helper.
            try:
                origin = git(HERE,'remote','get-url','--push','origin')
            except subprocess.CalledProcessError:
                origin = ''
            remote = SSH if origin in (SSH,SSH.removesuffix('.git')) else HTTPS
            push_table(remote,filename,table)
            url = f'{WEB}/blob/{BRANCH}/{filename}'
            write_json(state_path,dict(state,uploaded_sha256=digest,url=url))
            print(f'METRICS_PUBLISHED {url}',flush=True)
            return True
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as error:
        # Raw Git diagnostics can include credentials or local paths.
        print(f'METRICS_PENDING ({type(error).__name__}): check GitHub write access/network; '
              'local scores will be retried after the next evaluation.',flush=True)
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    raise SystemExit(0 if sync(parser.parse_args().out) else 1)
