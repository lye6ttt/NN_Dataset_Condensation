import json
import platform
from pathlib import Path

import torch

from kitanin.run_baselines import run_baselines
from kitanin.run_gm import run_gm
from kitanin.run_transfer import evaluate_architectures


def run_experiments(stamp='gpu_20261129', k=200):
    torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parent
    path = root / 'results/gpu' / stamp
    path.mkdir(parents=True, exist_ok=True)
    config = {'k': k, 'target_hours': 5, 'epochs': 300, 'full_epochs': 20, 'seeds': [42, 43, 44],
              'eval_seeds': [100, 101, 102], 'device': 'cuda', 'gpu': torch.cuda.get_device_name(),
              'cudnn_deterministic': True, 'python': platform.python_version(),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'datasets': ['FashionMNIST', 'CIFAR10'], 'ipc': [1, 10], 'gm_ipc50': False}
    (path / 'config.json').write_text(json.dumps(config, indent=2))
    completed = path / 'completed.json'
    done = json.loads(completed.read_text()) if completed.exists() else {}
    sources = []
    for name in ['FashionMNIST', 'CIFAR10']:
        baseline_tasks = [(10, ('full', 'random'))]
        ipcs = [10]
        if name == 'FashionMNIST':
            baseline_tasks = [(10, ('full', 'random', 'herding', 'kcenter')),
                              (1, ('random',)), (50, ('random',))]
            ipcs = [1, 10]
        for ipc, methods in baseline_tasks:
            task = f'{name}_baselines_ipc{ipc}'
            if task not in done:
                (path / 'status.txt').write_text(task)
                print(task, flush=True)
                result = run_baselines(name=name, ipc=ipc, epochs=300, full_epochs=20,
                                       seeds=(42, 43, 44), eval_seeds=(100, 101, 102),
                                       device='cuda', methods=methods)
                done[task] = str(result.relative_to(root))
                completed.write_text(json.dumps(done, indent=2))
        if name == 'FashionMNIST':
            sources.extend(root / done['FashionMNIST_baselines_ipc10'] / f'random_s{seed}'
                           for seed in [42, 43, 44])
        for seed in [42, 43, 44]:
            for ipc in ipcs:
                task = f'{name}_gm_ipc{ipc}_k{k}_s{seed}'
                if task not in done:
                    (path / 'status.txt').write_text(task)
                    print(task, flush=True)
                    result = run_gm(name=name, ipc=ipc, k=k, device='cuda', seeds=(seed,),
                                    run_stamp=stamp, checkpoint=True)[0]
                    done[task] = str(result.relative_to(root))
                    completed.write_text(json.dumps(done, indent=2))
                if name == 'FashionMNIST' and ipc == 10:
                    sources.append(root / done[task])
    for source in sources:
        task = 'transfer_' + source.parent.name + '_' + source.name
        if task not in done:
            (path / 'status.txt').write_text(task)
            print(task, flush=True)
            result = evaluate_architectures(source, device='cuda')
            done[task] = str(result.relative_to(root))
            completed.write_text(json.dumps(done, indent=2))
    (path / 'status.txt').write_text('done')
    print('done', flush=True)


if __name__ == '__main__':
    run_experiments()
