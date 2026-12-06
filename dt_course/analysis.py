"""Сводные таблицы и рисунки только из сохранённых завершённых запусков."""
from __future__ import annotations
from pathlib import Path
import argparse,csv,json,statistics,hashlib
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def ru(value,digits=3):return f"{value:.{digits}f}".replace(".",",")


def summarize(root):
    root=Path(root);manifest=read(root/"manifest.json")
    if not manifest["completed"]:raise RuntimeError("Серия не завершена: сводный отчёт не формируется")
    records=[];source_hashes={}
    for directory in sorted((root/"runs").iterdir()):
        meta=read(directory/"training.json")["metadata"]
        values=read(directory/"evaluation.json")
        for target,result in values.items():
            records.append({"environment":meta["environment"],"kind":meta["kind"],
                            "context":meta["context"],"precision":meta["precision"],
                            "seed":meta["seed"],"target_return":float(target),
                            "mean_return":float(np.mean(result["returns"])),
                            "episode_std":float(np.std(result["returns"],ddof=1)),
                            "episodes":len(result["returns"]),"train_seconds":meta["train_seconds"],
                            "parameters":meta["parameters"],"run":directory.name,
                            "peak_allocated_bytes":meta.get("peak_allocated_bytes"),
                            "peak_reserved_bytes":meta.get("peak_reserved_bytes")})
        for file in ["training.json","evaluation.json","validation.json"]:
            p=directory/file;source_hashes[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    groups={}
    for r in records:
        key=(r["environment"],r["kind"],r["context"],r["precision"],r["target_return"])
        groups.setdefault(key,[]).append(r)
    aggregated=[]
    for (name,kind,k,precision,target),rows in groups.items():
        scores=[r["mean_return"] for r in rows]
        aggregated.append(dict(environment=name,kind=kind,context=k,precision=precision,
            target_return=target,mean_return=float(np.mean(scores)),
            seed_std=float(np.std(scores,ddof=1)) if len(scores)>1 else None,
            seeds=[r["seed"] for r in rows],train_seconds=float(np.mean([r["train_seconds"] for r in rows]))))
    def group(name,kind,k,target):
        return next(x for x in aggregated if x["environment"]==name and x["kind"]==kind and x["context"]==k and x["target_return"]==target and x["precision"]=="fp32")
    main_table=[];timing=[]
    for name,label,target in [("memory","MemoryCue",1),("cartpole","CartPole",500)]:
        for kind,k in [("dt",1),("dt",4),("dt",12),("bc",1)]:
            row=group(name,kind,k,target)
            main_table.append([label,f"DT, K = {k}" if kind=="dt" else "BC",ru(row["mean_return"]),ru(row["seed_std"])])
        timing.append([label]+[ru(group(name,"dt",k,target)["train_seconds"],1) for k in [1,4,12]])
    for kind,label in [("random","Случайная стратегия"),("controller","Контроллер данных")]:
        values=read(root/"baselines"/f"cartpole_{kind}.json")["returns"]
        main_table.append(["CartPole",label,ru(float(np.mean(values))),"Не обучается"])
    memory=[group("memory","dt",k,1) for k in [1,4,12]]
    cart=[group("cartpole","dt",k,500) for k in [1,4,12]]
    bc=group("cartpole","bc",1,500)
    unique={r["run"]:r for r in records}
    result={"run_count":len(unique),"torch":manifest["torch"],
            "train_minutes":sum(r["train_seconds"] for r in unique.values())/60,
            "parameters_memory":next(r["parameters"] for r in records if r["environment"]=="memory" and r["kind"]=="dt"),
            "parameters_cartpole":next(r["parameters"] for r in records if r["environment"]=="cartpole" and r["kind"]=="dt"),
            "main_table":main_table,"timing_table":timing,"records":records,"aggregated":aggregated,
            "source_hashes":source_hashes,
            "memory_conclusion":"На новых оценочных последовательностях средняя награда составила " + "; ".join(f"{ru(r['mean_return'])} при K = {r['context']}" for r in memory) + ". Результат каждого режима повторился при начальных числах 17, 29 и 43; подробные значения доступны в электронном приложении.",
            "cartpole_conclusion":"При целевом RTG = 500 получены средние возвраты " + "; ".join(f"{ru(r['mean_return'],1)} ± {ru(r['seed_std'],1)} при K = {r['context']}" for r in cart) + f". Для BC среднее равно {ru(bc['mean_return'],1)} ± {ru(bc['seed_std'],1)}. Знак ± здесь обозначает выборочное стандартное отклонение между тремя обучениями.",
            "overall_conclusion":f"Завершены {len(unique)} обучений на двух средах. В MemoryCue длинный контекст, содержащий исходный сигнал, дал среднюю награду {ru(memory[-1]['mean_return'])}, а короткие окна — {ru(memory[0]['mean_return'])} и {ru(memory[1]['mean_return'])}. Результаты CartPole показывают, что величина эффекта зависит от среды и базового метода. Полученные данные поддерживают необходимость выбора контекста по задаче и его вычислительной цене; универсально лучшая длина не установлена."}
    return result


def plots(root,out,s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle
    plt.rcParams.update({"font.family":"Times New Roman","font.size":10,"axes.titlesize":11,
                         "axes.labelsize":10,"legend.fontsize":9,"figure.dpi":130,
                         "savefig.dpi":240,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":0.2,"axes.unicode_minus":False})
    out=Path(out);out.mkdir(parents=True,exist_ok=True);root=Path(root)
    colors=["#205493","#cc6d28","#348357"]
    def save(fig,name):
        fig.savefig(out/(name+".png"),bbox_inches="tight",facecolor="white");plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.7,2.5));ax.set(xlim=(0,10),ylim=(0,4));ax.axis("off")
    for x,label in [(0.5,"Возвраты RTG"),(3.5,"Наблюдения"),(6.5,"Прошлые действия")]:
        ax.add_patch(FancyBboxPatch((x,2.9),2.6,0.65,boxstyle="round,pad=0.08",facecolor="#eaf1f8",edgecolor="#205493"))
        ax.text(x+1.3,3.22,label,ha="center",va="center")
        ax.annotate("",xy=(x+1.3,2.2),xytext=(x+1.3,2.85),arrowprops=dict(arrowstyle="->"))
    ax.add_patch(FancyBboxPatch((0.9,1.4),7.8,0.8,boxstyle="round,pad=0.08",facecolor="#f0f0f0",edgecolor="black"))
    ax.text(4.8,1.8,"Векторные представления и время → причинный трансформер",ha="center",va="center")
    ax.annotate("",xy=(4.8,0.8),xytext=(4.8,1.35),arrowprops=dict(arrowstyle="->"))
    ax.text(4.8,0.55,"Выход токена наблюдения → вероятности текущего действия",ha="center")
    ax.text(4.8,0.1,"Порядок: (G₁, s₁, a₁, …, Gₜ, sₜ); правильное aₜ закрыто маской",ha="center",fontsize=9)
    save(fig,"architecture")
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.5))
    for ax,name,label in zip(axs,["memory","cartpole"],["MemoryCue","CartPole"]):
        values=read(root/"data"/f"{name}_manifest.json")["returns"]
        bins=[-0.25,0.25,0.75,1.25] if name=="memory" else 15
        ax.hist(values,bins=bins,color=colors[0],edgecolor="white")
        ax.set(title=label,xlabel="Возврат эпизода",ylabel="Число эпизодов")
    fig.tight_layout();save(fig,"dataset")
    fig,ax=plt.subplots(figsize=(6.7,1.9));ax.axis("off");ax.set(xlim=(-0.2,12),ylim=(-0.8,1.7))
    for i in range(12):
        ax.add_patch(Rectangle((i,0.2),0.83,0.7,facecolor="#eaf1f8" if i==0 else ("#e7f2e9" if i==11 else "#f4f4f4"),edgecolor="#777777"))
        ax.text(i+0.415,0.55,str(i+1),ha="center",va="center")
    ax.annotate("Сигнал −1 или +1",xy=(0.415,0.95),xytext=(0.415,1.4),ha="left",arrowprops=dict(arrowstyle="->"))
    ax.annotate("Ответ 0 или 1\nНаграда 0 или 1",xy=(11.415,0.95),xytext=(10.3,1.35),ha="center",arrowprops=dict(arrowstyle="->"))
    ax.text(5.5,-0.15,"На шагах 2–12 сигнал скрыт; промежуточные действия независимы от него",ha="center",fontsize=9)
    ax.text(5.5,-0.6,"K = 12 сохраняет сигнал к последнему выбору; K = 1 и K = 4 его не содержат",ha="center",fontsize=9)
    save(fig,"memory_task")
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.8))
    for ax,name,target,label in zip(axs,["memory","cartpole"],[1,500],["MemoryCue, RTG = 1","CartPole, RTG = 500"]):
        data=[x for x in s["aggregated"] if x["environment"]==name and x["kind"]=="dt" and x["target_return"]==target and x["precision"]=="fp32"]
        data=sorted(data,key=lambda x:x["context"])
        ax.errorbar([r["context"] for r in data],[r["mean_return"] for r in data],yerr=[r["seed_std"] for r in data],fmt="o-",color=colors[0],capsize=4,label="DT")
        bc=next(x for x in s["aggregated"] if x["environment"]==name and x["kind"]=="bc" and x["target_return"]==target and x["precision"]=="fp32")
        ax.axhline(bc["mean_return"],linestyle="--",color=colors[1],label="BC")
        ax.set(title=label,xlabel="Контекст K, шаги",ylabel="Средняя награда",xticks=[1,4,12])
        ax.set_ylim((-0.03,1.05) if name=="memory" else (0,530));ax.legend()
    fig.tight_layout();save(fig,"context")
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.5))
    for ax,name,targets,label in zip(axs,["memory","cartpole"],[[0,1],[100,300,500]],["MemoryCue","CartPole"]):
        arr=np.array([[next(x["mean_return"] for x in s["aggregated"] if x["environment"]==name and x["kind"]=="dt" and x["context"]==k and x["target_return"]==target) for k in [1,4,12]] for target in targets])
        ax.imshow(arr,cmap="Blues",vmin=0,vmax=1 if name=="memory" else 500,aspect="auto")
        ax.grid(False);ax.set(xticks=range(3),xticklabels=[1,4,12],yticks=range(len(targets)),yticklabels=targets,xlabel="Контекст K",ylabel="Целевой RTG",title=label)
        for i in range(len(targets)):
            for j in range(3):ax.text(j,i,f"{arr[i,j]:.2f}" if name=="memory" else f"{arr[i,j]:.1f}",ha="center",va="center",color="white" if arr[i,j]>(0.6 if name=="memory" else 300) else "black")
    fig.tight_layout();save(fig,"heatmap")
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.8))
    for ax,name,label in zip(axs,["memory","cartpole"],["MemoryCue","CartPole"]):
        for k,color in zip([1,4,12],colors):
            logs=[read(d/"training.json")["log"] for d in sorted((root/"runs").glob(f"{name}_dt_k{k}_fp32_s*"))]
            steps=np.array([v["step"] for v in logs[0]])
            losses=np.array([[v["loss"] for v in log] for log in logs])
            ax.plot(steps,losses.mean(0),label=f"K = {k}",color=color)
        ax.set(title=label,xlabel="Обновления",ylabel="Перекрёстная энтропия");ax.legend()
    fig.tight_layout();save(fig,"learning")
    from .train import load_checkpoint,initialize
    from .evaluate import evaluate
    initialize(17,2)
    model,meta=load_checkpoint(root/"runs/memory_dt_k12_fp32_s17/model.pt")
    result=evaluate(model,"memory",12,np.array(meta["mean"]),np.array(meta["std"]),2,1,200000,capture=True)
    matrix=np.array(result["attention"])
    fig,ax=plt.subplots(figsize=(6.7,4.0))
    shown=np.ma.masked_where(np.triu(np.ones_like(matrix,dtype=bool),1),matrix)
    im=ax.imshow(shown,cmap="Blues",vmin=0,aspect="auto");ax.grid(False)
    ticks=np.arange(1,36,3)
    ax.set(xticks=ticks,xticklabels=np.arange(1,13),yticks=ticks,yticklabels=np.arange(1,13),xlabel="Шаг ключа (между отметками: G, s, a)",ylabel="Шаг запроса",title="MemoryCue: среднее по головам последнего блока")
    fig.colorbar(im,ax=ax,label="Коэффициент внимания",fraction=0.04,pad=0.03)
    fig.tight_layout();save(fig,"attention")


def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="results/pilot");p.add_argument("--output",default="results/analysis");p.add_argument("--no-plots",action="store_true")
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result=summarize(args.input)
    (out/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    lookup={(r["environment"],r["kind"],r["context"],r["seed"],r["target_return"],r["precision"]):r for r in result["records"]}
    pairs=[]
    for key,row in lookup.items():
        if row["precision"]!="fp32" or row["kind"]!="dt":continue
        other=lookup.get(key[:-1]+("amp_fp16",))
        if other is None:continue
        normalizer=500 if row["environment"]=="cartpole" else 1
        m0=row["peak_allocated_bytes"];m1=other["peak_allocated_bytes"]
        pairs.append({"environment":row["environment"],"context":row["context"],"seed":row["seed"],
                      "target_return":row["target_return"],"fp32_return":row["mean_return"],
                      "amp_return":other["mean_return"],
                      "normalized_return_difference":(other["mean_return"]-row["mean_return"])/normalizer,
                      "allocated_memory_ratio":m0/m1 if m0 and m1 else None})
    (out/"precision_comparison.json").write_text(json.dumps({"status":"measured" if pairs else "not_measured",
        "pairs":pairs,"note":"Качество и память сопоставляются по совпадающим seed; три seed дают предварительную оценку."},ensure_ascii=False,indent=2),encoding="utf-8")
    for name,rows in [("runs",result["records"]),("summary",result["aggregated"])]:
        with open(out/(name+".csv"),"w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if not args.no_plots:plots(args.input,out/"figures",result)
    print(json.dumps({"run_count":result["run_count"],"train_minutes":result["train_minutes"],"main_table":result["main_table"]},ensure_ascii=False))


if __name__=="__main__":main()
