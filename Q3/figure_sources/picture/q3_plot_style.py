"""Q3 server plotting defaults; scientific values must come from saved results."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
COLORS={'Text':'#4C78A8','Audio':'#E28E2C','Vision':'#59A14F','Ours':'#8C6BB1','Warning':'#C96A62','Baseline':'#7A7A7A','TextBody':'#2B2B2B','Grid':'#DDE2E7','Panel':'#F5F7FA','Background':'#FFFFFF'}
def apply_style():
    for path in (Path(__file__).resolve().parents[1]/'fonts').glob('*.otf'):
        font_manager.fontManager.addfont(str(path))
    fonts={name:font_manager.findfont(font_manager.FontProperties(family=name),fallback_to_default=False) for name in ['Noto Sans CJK SC','STIXGeneral']}
    plt.rcParams.update({'font.family':'Noto Sans CJK SC','mathtext.fontset':'stix','font.size':9,'axes.titlesize':10.5,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'lines.linewidth':1.8,'grid.linewidth':.5,'grid.color':COLORS['Grid'],'figure.facecolor':'white','axes.facecolor':'white','text.color':COLORS['TextBody'],'axes.labelcolor':COLORS['TextBody'],'savefig.dpi':600,'savefig.facecolor':'white','axes.unicode_minus':False})
    return fonts
if __name__=='__main__':
    import csv,shutil,hashlib
    root=Path(__file__).resolve().parents[2];out=root/'picture/demos';out.mkdir(parents=True,exist_ok=True)
    src=root/'outputs_q3_final/modality_ablation_valid.csv';saved=root/'picture/source_data/modality_ablation_valid.csv';saved.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,saved)
    fonts=apply_style()
    with src.open() as f:rows=list(csv.DictReader(f))
    counts={m:sum(r['main_modality']==m for r in rows) for m in ['Text','Audio','Vision']}
    assert counts=={'Text':588,'Audio':42,'Vision':98}
    fig,ax=plt.subplots(figsize=(16.8/2.54,7/2.54),layout='constrained')
    bars=ax.bar(list(counts),list(counts.values()),color=[COLORS[m] for m in counts],width=.55)
    ax.set_ylabel('验证样本数');ax.set_ylim(0,670)
    ax.bar_label(bars,labels=[str(v) for v in counts.values()],padding=4,fontsize=9)
    ax.set_axisbelow(True);ax.grid(axis='y')
    fig.savefig(out/'style_check_valid_modality.png',dpi=600);plt.close(fig)
    (out/'verification.json').write_text(json.dumps({'fonts':fonts,'dpi':600,'counts':counts,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'scope':'style check only; existing paper figures and results untouched'},ensure_ascii=False,indent=2))
    print(json.dumps({'fonts':fonts,'counts':counts,'output':str(out)},ensure_ascii=False))
