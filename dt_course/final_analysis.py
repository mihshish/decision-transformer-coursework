"""Аудит и анализ итоговой серии: парные различия, память, рисунки."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

import numpy as np

from .data import load_dataset, returns_to_go, sha256_file, split_episodes
from .final_study import FINISHED, REGIMES, key, read_json, write_json

MIB=2**20
REGIME_NAMES={('angle','dt',1,'fp32'):'Угол, DT K = 1',('angle','dt',4,'fp32'):'Угол, DT K = 4',
    ('angle','dt',12,'fp32'):'Угол, DT K = 12',('full','dt',1,'fp32'):'Полное, DT K = 1',
    ('full','dt',4,'fp32'):'Полное, DT K = 4',('angle','bc',1,'fp32'):'Угол, BC',
    ('full','dt',1,'cpu_amp_fp16'):'Полное, AMP FP16 K = 1'}


def paired_summary(differences):
    """Парная оценка для заранее предусмотренных восьми начальных состояний.

    differences[seed,episode] keeps common episode indices across all modes.
    t-limits condition on the fixed episode panel; the bootstrap additionally
    varies the panel by resampling common columns and complete seed rows.
    """
    arr=np.asarray(differences,dtype=np.float64)
    assert arr.ndim==2 and arr.shape[0]==8 and arr.shape[1]>1 and np.isfinite(arr).all()
    estimates=arr.mean(axis=1)
    average=float(estimates.mean())
    sd=float(estimates.std(ddof=1));se=sd/math.sqrt(len(estimates))
    t_two,t_one=2.3646242515927844,1.894578605061305
    rng=np.random.default_rng(202611187)
    b=np.empty(4000)
    for i in range(len(b)):
        rows=rng.integers(arr.shape[0],size=arr.shape[0]);cols=rng.integers(arr.shape[1],size=arr.shape[1])
        b[i]=arr[np.ix_(rows,cols)].mean()
    positive=int((estimates>0).sum());negative=int((estimates<0).sum())
    pairs=positive+negative
    sign_p=min(1.0,2*sum(math.comb(pairs,i) for i in range(min(positive,negative)+1))/2**pairs)
    return {'seed_differences':estimates.tolist(),'mean':average,'seed_sd':sd,
        't_interval_95':[average-t_two*se,average+t_two*se],
        't_lower_one_sided_95':average-t_one*se,
        'bootstrap_interval_95':np.quantile(b,[0.025,0.975]).tolist(),
        'bootstrap_lower_one_sided_95':float(np.quantile(b,0.05)),
        'sign_positive':positive,'sign_negative':negative,'sign_test_two_sided_p':sign_p}


def audit_dataset(root,protocol,data):
    dataset=root/'data'/'pendulum.npz';records=load_dataset(dataset)
    assert sha256_file(dataset)==data['sha256']
    a,b=split_episodes(records,protocol['split_seed'])
    assert len(records)==protocol['data_episodes']
    for partition,ids in [(a,data['training_ids']),(b,data['validation_ids'])]:
        assert [r['episode_id'] for r in partition]==ids
    assert len(set(data['training_ids'])|set(data['validation_ids']))==len(records)
    for record in records:
        assert len(record['actions'])==len(record['states'])==200
        assert record['states'].shape==(200,3) and np.isfinite(record['states']).all()
        assert np.isin(record['actions'],[0,1,2]).all() and (record['rewards']<=0).all()
        np.testing.assert_array_equal(returns_to_go(record['rewards']),record['rtg'])
    expected=float(np.quantile([r['rtg'][0] for r in a],protocol['target_quantile']))
    assert math.isclose(expected,data['target_return'],abs_tol=1e-8)
    seeds=list(range(protocol['eval_seed'],protocol['eval_seed']+protocol['eval_episodes']))
    assert not {t['seed'] for t in records}&set(seeds)
    return seeds


def load_runs(root,protocol,data,seeds):
    actual={p.name for p in (root/'runs').iterdir() if p.is_dir()}
    regimes=[tuple(value) for value in protocol['regimes']]
    assert tuple(regimes)==REGIMES
    expected={key(setting,seed) for setting in regimes for seed in protocol['seeds']}
    assert actual==expected,(expected-actual,actual-expected)
    rows=[];returns={};initial_hashes={}
    for setting in regimes:
        obs,kind,k,precision=setting
        group=[]
        for seed in protocol['seeds']:
            name=key(setting,seed);directory=root/'runs'/name
            complete=read_json(directory/FINISHED)
            for filename,h in complete['sha256'].items():assert sha256_file(directory/filename)==h,(name,filename)
            train=read_json(directory/'training.json');m=train['metadata'];v=read_json(directory/'validation.json')
            e=read_json(directory/'evaluation.json');scores=np.array(e['returns'],np.float64)
            assert m['environment']=='pendulum_'+obs and m['context']==k and m['kind']==kind
            assert m['precision']==precision and m['seed']==seed and m['device']=='cpu'
            assert m['logit_dtype']==('torch.float32' if precision=='fp32' else 'torch.float16')
            assert m['parameter_dtype']=='torch.float32' and m['peak_allocated_bytes'] is None
            assert m['training_episode_ids']==data['training_ids']
            assert m['target_actions']==protocol['steps']*protocol['batch_size']
            assert [m[k] for k in ['steps','batch_size','threads','learning_rate']]==[protocol[k] for k in ['steps','batch_size','threads','learning_rate']]
            assert (m['model_config']['width'],m['model_config']['act_dim'])==(protocol['width'],3)
            assert math.isclose(m['target_return'],data['target_return']) and math.isclose(e['target_return'],data['target_return'])
            assert e['episode_seeds']==seeds and len(scores)==len(seeds)
            assert (scores<=0).all() and (scores>=-200*(np.pi**2+0.1*8**2+0.001*2**2)-1e-5).all()
            assert np.isfinite(scores).all() and math.isclose(float(scores.mean()),complete['mean_return'])
            assert all(np.isfinite(p['loss']) for p in train['log'])
            assert [p['step'] for p in v['checkpoints']]==protocol['validation_steps']
            assert v['windows']==protocol['validation_windows']
            assert all(np.isfinite(p['loss']) for p in v['checkpoints'])
            if kind=='dt':initial_hashes.setdefault(seed,set()).add(m['initial_parameter_sha256'])
            rows.append({'run':name,'observation':obs,'model':kind,'context':k,'precision':precision,'seed':seed,
                'j':float(scores.mean()),'episode_sd':float(scores.std(ddof=1)),
                'train_seconds':m['train_seconds_net'],'validation':v['checkpoints'],
                'skips':m['skipped_steps'],'parameters':m['parameters']})
            group.append(scores)
        returns[setting]=np.stack(group)
    assert all(len(h)==1 for h in initial_hashes.values()),'Нарушено попарное сравнение инициализаций DT'
    return rows,returns


def audit_memory(root,config):
    path=root/'memory';table=read_json(path/'measurements.json')
    contexts=config['memory_contexts'];n=config['memory_repeats'];rows=table['results']
    assert table['contexts']==contexts and table['repeats']==n
    wanted={(k,p,r) for k in contexts for p in ['fp32','cpu_amp_fp16'] for r in range(1,n+1)}
    assert len(rows)==len(wanted) and {(r['context'],r['precision'],r['repeat']) for r in rows}==wanted
    used=[]
    for row in rows:
        k,p,r=(row[key] for key in ['context','precision','repeat'])
        stem=f'k{k}_{p}_{r}';events=path/(stem+'.allocations.json.gz')
        assert sha256_file(events)==row['trace_events_sha256']
        assert row==read_json(path/(stem+'.json'))
        assert [row[name] for name in ['width','layers','batch_size','seed','threads']]==[
            *[config[name] for name in ['width','layers','batch_size']],config['seeds'][0],config['threads']]
        with gzip.open(events,'rt',encoding='utf-8') as f:log=json.load(f)
        assert len(log)==row['trace_events_count']
        live=0
        for _,delta,total in log:
            live+=delta;assert live==total and live>=0
        # The trace ends at the boundary of the measured region, except the
        # final record_function exit, which does not allocate tensors.
        assert max(total for ts,_,total in log if ts>=0)==row['peak_traced_bytes']
        assert [total for ts,_,total in log if ts<0][-1]==row['pre_step_traced_bytes']
        assert row['peak_with_inputs_bytes']==row['peak_traced_bytes']+row['input_bytes']
        assert row['param_dtype']=='torch.float32'
        assert len(row['time_seconds'])==25 and all(t>0 for t in row['time_seconds'])
        assert row['median_step_seconds']==statistics.median(row['time_seconds'])
        used.append(row)
    summary=[]
    for context in contexts:
        a,b=[[next(r for r in used if (r['context'],r['precision'],r['repeat'])==(context,mode,i+1))
              for i in range(n)] for mode in ['fp32','cpu_amp_fp16']]
        assert all(x['parameters_bytes']==y['parameters_bytes'] and x['optimizer_bytes']==y['optimizer_bytes']
            and x['input_bytes']==y['input_bytes'] for x,y in zip(a,b))
        ratio=[x['peak_with_inputs_bytes']/y['peak_with_inputs_bytes'] for x,y in zip(a,b)]
        def row_summary(data):
            peaks=[r['peak_with_inputs_bytes']/MIB for r in data]
            millis=[r['median_step_seconds']*1e3 for r in data]
            win=[r['windows_after_unprofiled']['peak_private_commit_bytes']/MIB for r in data if r['windows_after_unprofiled']]
            return {'peak_mib':statistics.median(peaks),'peak_range_mib':[min(peaks),max(peaks)],
                    'milliseconds':statistics.median(millis),'milliseconds_range':[min(millis),max(millis)],
                    'windows_peak_commit_mib':statistics.median(win) if win else None}
        summary.append({'context':context,'fp32':row_summary(a),'cpu_amp_fp16':row_summary(b),
                        'ratio':statistics.median(ratio),'ratio_range':[min(ratio),max(ratio)],
                        'input_bytes':a[0]['input_bytes'],'parameters_bytes':a[0]['parameters_bytes'],
                        'optimizer_bytes':a[0]['optimizer_bytes']})
    return summary,used


def summarize(root):
    status=read_json(root/'manifest.json');p=read_json(root/'protocol.json');d=read_json(root/'data_manifest.json')
    assert status['completed'] and status['dataset_sha256']==d['sha256']
    assert p['primary_context_comparison']==['angle',12,1] and p['primary_precision_comparison']==['full',1]
    assert p['confidence_level']==0.95 and len(p['seeds'])==8
    seeds=audit_dataset(root,p,d);baselines=read_json(root/'baselines.json')
    for name,b in baselines.items():
        assert b['episode_seeds']==seeds and len(b['returns'])==len(seeds)
        assert math.isclose(np.mean(b['returns']),b['mean'])
    origin=baselines['random']['mean'];unit=baselines['teacher']['mean']-origin
    assert unit>0
    runs,by_setting=load_runs(root,p,d,seeds)
    assert len(runs)==status['run_count']
    groups=[]
    for setting,arr in by_setting.items():
        matching=[r for r in runs if (r['observation'],r['model'],r['context'],r['precision'])==setting]
        seedscores=arr.mean(1);obs,model,k,mode=setting
        groups.append({'setting':list(setting),'observation':obs,'model':model,'context':k,'precision':mode,
                        'label':REGIME_NAMES[setting],'j':float(seedscores.mean()),
                        'seed_sd':float(seedscores.std(ddof=1)),'seed_j':seedscores.tolist(),
                        'normalized_j':float((seedscores.mean()-origin)/unit),
                        'parameters':matching[0]['parameters'],'skips':sum(r['skips'] for r in matching),
                        'train_seconds':float(np.mean([r['train_seconds'] for r in matching])),
                        'val_steps':p['validation_steps'],
                        'val_mean':np.mean([[v['loss'] for v in r['validation']] for r in matching],axis=0).tolist(),
                        'val_sd':np.std([[v['loss'] for v in r['validation']] for r in matching],axis=0,ddof=1).tolist()})
    a=lambda obs,k:by_setting[obs,'dt',k,'fp32']
    contrast={'angle_12_minus_1':paired_summary(a('angle',12)-a('angle',1)),
              'angle_4_minus_1':paired_summary(a('angle',4)-a('angle',1)),
              'full_4_minus_1':paired_summary(a('full',4)-a('full',1)),
              'interaction_at_k4':paired_summary((a('angle',4)-a('angle',1))-(a('full',4)-a('full',1)))}
    amp=by_setting['full','dt',1,'cpu_amp_fp16']
    precision=paired_summary((amp-a('full',1))/unit)
    precision['raw_difference']=float((amp-a('full',1)).mean())
    precision['margin']=p['quality_margin']
    precision['within_margin']=precision['t_lower_one_sided_95']>=-p['quality_margin']
    memory,mem_rows=audit_memory(root,p)
    primary=next(r for r in memory if r['context']==p['primary_precision_comparison'][1])
    precision['memory_ratio']=primary['ratio'];precision['memory_ratio_target']=p['memory_ratio_target']
    precision['memory_rule_met']=primary['ratio']>=p['memory_ratio_target']
    precision['joint_hypothesis_supported']=precision['within_margin'] and precision['memory_rule_met']
    return {'protocol':p,'dataset':d,'status':status,'runs':runs,'groups':groups,'baseline':baselines,
            'contrasts':contrast,'precision':precision,'memory':memory,'memory_runs':mem_rows,
            'normalization':{'origin':origin,'unit':unit,'teacher':baselines['teacher']['mean']}}


def plots(out,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.titlesize':12,
        'axes.labelsize':11,'legend.fontsize':9,'figure.dpi':130,'savefig.dpi':260,
        'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'grid.alpha':0.22})
    comma=FuncFormatter(lambda x,pos:f'{x:g}'.replace('-', '−').replace('.',','))
    blue='#205493';orange='#a94f25';gray='#777777';green='#35664e'
    out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout(pad=0.9);fig.savefig(out/(name+'.png'),facecolor='white',bbox_inches='tight');plt.close(fig)
    groups={tuple(g['setting']):g for g in s['groups']}
    fig,axes=plt.subplots(1,2,figsize=(6.7,3.05),sharey=True)
    for obs,ks,title,ax in [('angle',[1,4,12],'Угловое наблюдение',axes[0]),('full',[1,4],'Полное наблюдение',axes[1])]:
        data=[groups[obs,'dt',k,'fp32'] for k in ks]
        x=np.arange(len(ks))
        for scores in np.array([g['seed_j'] for g in data]).T:ax.plot(x,scores,'.-',color=blue,alpha=.23,lw=.8)
        ax.errorbar(x,[g['j'] for g in data],yerr=[g['seed_sd'] for g in data],fmt='o-',color=blue,capsize=4,label='DT: среднее ± СКО')
        ax.axhline(s['normalization']['origin'],color=gray,ls=':',label='Случайная стратегия')
        ax.axhline(s['normalization']['teacher'],color=green,ls='--',label='Контроллер данных')
        if obs=='angle':
            g=groups['angle','bc',1,'fp32']
            ax.errorbar([-.23],[g['j']],yerr=[g['seed_sd']],color=orange,fmt='s',capsize=4,label='BC')
        ax.set(title=title,xlabel='Длина контекста K, шаги',xticks=x,xticklabels=ks,xlim=(-.45,len(x)-.65))
        ax.yaxis.set_major_formatter(comma)
        if obs=='angle':ax.legend(loc='best',framealpha=.95)
    axes[0].set_ylabel('Возврат эпизода J');save(fig,'pendulum_context')

    fig,axes=plt.subplots(1,2,figsize=(6.7,2.65),sharey=True)
    for obs,ks,title,ax in [('angle',[1,4,12],'Угловое наблюдение',axes[0]),('full',[1,4],'Полное наблюдение',axes[1])]:
        for k,color in zip(ks,[blue,orange,green]):
            g=groups[obs,'dt',k,'fp32'];x=g['val_steps'];y=np.array(g['val_mean']);d=np.array(g['val_sd'])
            ax.plot(x,y,'.-',label=f'K = {k}',color=color);ax.fill_between(x,y-d,y+d,color=color,alpha=.13)
        ax.set(title=title,xlabel='Обновления параметров',xticks=s['protocol']['validation_steps']);ax.legend()
        ax.yaxis.set_major_formatter(comma)
    axes[0].set_ylabel('Ошибка на проверочных окнах');save(fig,'pendulum_learning')

    fig,axes=plt.subplots(1,2,figsize=(6.7,2.7))
    x=np.arange(len(s['memory']));measure=s['memory'];w=.33
    for i,(mode,color,label) in enumerate([('fp32',blue,'FP32'),('cpu_amp_fp16',orange,'AMP FP16')]):
        height=[r[mode]['peak_mib'] for r in measure]
        axes[0].bar(x+(i-.5)*w,height,width=w,color=color,label=label)
    axes[0].set(ylabel='Пик памяти, МиБ',xlabel='Длина контекста K, шаги',xticks=x,
                xticklabels=[r['context'] for r in measure]);axes[0].legend()
    y=[r['ratio'] for r in measure]
    axes[1].plot(x,y,'o-',color=blue,label='Измерение')
    axes[1].axhline(s['precision']['memory_ratio_target'],color=orange,ls='--',label='Порог 1,8')
    axes[1].axhline(1,color=gray,lw=.8,ls=':')
    axes[1].set(ylabel='Отношение FP32 / AMP FP16',xlabel='Длина контекста K, шаги',xticks=x,
                xticklabels=[r['context'] for r in measure],ylim=(min(.75,min(y)-.15),max(2,max(y)+.1)))
    axes[1].legend()
    for ax in axes:ax.yaxis.set_major_formatter(comma)
    save(fig,'cpu_precision_memory')

    q=s['precision'];fig,ax=plt.subplots(figsize=(6.7,2.8))
    dif=q['seed_differences'];ys=np.arange(len(dif));mean=q['mean'];lo,hi=q['t_interval_95']
    ax.scatter(dif,ys,color=blue,s=20,label='Пара запусков')
    ax.errorbar([mean],[len(dif)+.25],xerr=[[mean-lo],[hi-mean]],fmt='D',color=green,capsize=4,label='Среднее и 95 % ДИ')
    ax.axvline(0,color=gray,ls=':');ax.axvline(-q['margin'],color=orange,ls='--',label='Граница −0,05')
    ax.invert_yaxis();ax.set(xlabel='Разность нормированных наград AMP FP16 − FP32',ylabel='Начальное число',
        yticks=list(ys)+[len(dif)+.25],yticklabels=[*map(str,s['protocol']['seeds']),'Среднее'])
    ax.xaxis.set_major_formatter(comma);ax.legend(loc='best',framealpha=.95);save(fig,'cpu_precision_quality')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/final'))
    parser.add_argument('--out',type=Path,default=Path('results/final_analysis'))
    parser.add_argument('--no-plots',action='store_true')
    a=parser.parse_args();s=summarize(a.root)
    write_json(a.out/'summary.json',s)
    fields=['run','observation','model','context','precision','seed','j','episode_sd','train_seconds','skips','parameters']
    with (a.out/'runs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(s['runs'])
    if not a.no_plots:plots(a.out/'figures',s)
    precision = s['precision']
    print(f'Аудит: {len(s["runs"])} запусков, {len(s["memory_runs"])} замеров. '
          f'Отношение пиков памяти FP32/AMP = {precision["memory_ratio"]:.3f}, '
          f'разность нормированных наград AMP - FP32 = {precision["mean"]:.5f}.')


if __name__=='__main__':main()
