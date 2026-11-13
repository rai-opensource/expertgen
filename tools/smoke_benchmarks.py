"""Run each released scene in a fresh Isaac Sim process."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('automate', 'anytask'), required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('outputs/smoke.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--task-ids', nargs='+', help='Optional subset for targeted checks')
    args = parser.parse_args()
    tasks = args.task_ids or (list(range(8)) if args.benchmark == 'anytask' else
                             ['00032', '00081', '00175', '00308', '00506', '00581', '00703', '00783'])
    results = []
    for task in tasks:
        output = args.output.with_suffix('') / str(task)
        result_file = output / 'result.json'
        if result_file.exists():
            result_file.unlink()
        command = [sys.executable, '-u', '-m', 'expertgen.run', '--mode', 'smoke',
                   '--benchmark', args.benchmark, '--task', str(task), '--prior', str(args.prior.resolve()),
                   '--steps', str(args.steps), '--num-envs', str(args.num_envs), '--device', args.device,
                   '--output', str(output)]
        if args.headless:
            command.append('--headless')
        subprocess.run(command, check=True)
        # Kit can exit early with status zero: require an explicit completion record.
        results.append(json.loads(result_file.read_text()))
        print('PASS', args.benchmark, task, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
