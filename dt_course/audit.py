"""Проверка комплектности и повторное оценивание сохранённых результатов."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np

from .data import load_dataset,returns_to_go
from .train import load_checkpoint,initialize
from .evaluate import evaluate


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    root=Path('results/pilot');out=Path('results/audits');out.mkdir(parents=True,exist_ok=True)
    manifest=read(root/'manifest.json')
    assert manifest['completed']
    expected={(env,kind,k,seed) for env in ['memory','cartpole'] for seed in [17,29,43]
              for kind,k in [('dt',1),('dt',4),('dt',12),('bc',1)]}
    observed=set();checks=[]
    for directory in (root/'runs').iterdir():
        meta=read(directory/'training.json')['metadata']
        observed.add((meta['environment'],meta['kind'],meta['context'],meta['seed']))
        assert meta['target_actions']==meta['steps']*meta['batch_size']
        assert meta['skipped_steps']==0
        assert meta['precision']=='fp32' and meta['device']=='cpu'
        evaluation=read(directory/'evaluation.json')
        assert all(np.isfinite(value) for r in evaluation.values() for value in r['returns'])
        assert (directory/'model.pt').stat().st_size>0
    assert expected==observed
    checks.append('All 24 predefined configurations completed; finite results; zero skipped updates')
    for name in ['memory','cartpole']:
        data=read(root/'data'/f'{name}_manifest.json')
        assert not set(data['training_ids'])&set(data['validation_ids'])
        raw=load_dataset(root/'data'/f'{name}.npz')
        assert not set(t['seed'] for t in raw)&set(range(100000,100200))
        for t in raw:np.testing.assert_array_equal(t['rtg'],returns_to_go(t['rewards']))
    checks.append('Episode split disjoint; RTG verified to each episode end; evaluation seeds are new')
    summary=Path('results/analysis/summary.json').read_bytes()
    rebuilt=Path('results/audits/rebuilt/summary.json').read_bytes()
    assert summary==rebuilt
    checks.append('Summary rebuilt byte-for-byte from saved raw measurements')
    initialize(17,2)
    rechecks=[]
    for name,episodes,target in [('memory',200,1),('cartpole',40,500)]:
        directory=root/'runs'/f'{name}_dt_k12_fp32_s17'
        model,meta=load_checkpoint(directory/'model.pt')
        original=read(directory/'evaluation.json')[str(target)]
        result=evaluate(model,name,12,np.array(meta['mean']),np.array(meta['std']),episodes,target,100000)
        assert result['returns']==original['returns']
        new=evaluate(model,name,12,np.array(meta['mean']),np.array(meta['std']),episodes,target,200000)
        record={'environment':name,'original_returns_equal':True,
                'new_seed_start':200000,'new_mean_return':float(np.mean(new['returns'])),
                'new_returns':new['returns']}
        rechecks.append(record)
        del model
    checks.append('Representative saved DT models reload and reproduce original evaluation returns')
    result={'passed':True,'checks':checks,'configuration_count':len(observed),'representative_rechecks':rechecks,
            'summary_sha256':hashlib.sha256(summary).hexdigest()}
    (out/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'checks':checks,'recheck_means':[(x['environment'],x['new_mean_return']) for x in rechecks]},ensure_ascii=False))


if __name__=='__main__':main()
