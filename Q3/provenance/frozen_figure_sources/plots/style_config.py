"""Shared Q3 publication style. No scientific values belong here."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parents[1]
MODALITY={'Text':'#4C78A8','Audio':'#E28E2C','Vision':'#59A14F'}
CLASS={'Negative':'#647A9B','Neutral':'#C5A45F','Positive':'#69A490'}
MODEL={'M1':'#697782','M2':'#9AA2A9','M3':'#826AA6','M4':'#515A63'}
MARKERS={'M1':'o','M2':'s','M3':'D','M4':'^'}
METRIC={'Macro-F1':'#826AA6','Neutral Recall':'#4C78A8','Positive Recall':'#E28E2C','MAE':'#826AA6'}
FUSION='#826AA6';WARNING='#BD796F';BASELINE='#89919A';INK='#343B43'
WIDTH_CM=16.8;DPI=450
def apply_style():
 for n in ['times.ttf','timesbd.ttf','simsun.ttc']:
  p=ROOT/'picture/fonts'/n
  if p.exists():fm.fontManager.addfont(str(p))
 for name in ['Times New Roman','SimSun']:fm.findfont(fm.FontProperties(family=name),fallback_to_default=False)
 plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.3,'grid.color':'#DFE3E8','grid.linewidth':.5,'legend.frameon':False,'axes.unicode_minus':False,'savefig.facecolor':'white','figure.facecolor':'white'})
def export(fig,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 for ext in ['png','pdf','svg']:fig.savefig(path.with_suffix('.'+ext),dpi=DPI,facecolor='white')
 fig.savefig(path.parent/(path.name+'_preview.png'),dpi=180,facecolor='white')
