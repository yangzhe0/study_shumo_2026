"""Shared Q3 publication style. No scientific values belong here."""
from pathlib import Path
import os
OUTPUT=Path(os.environ['Q3_FIGURE_OUTPUT'])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
ROOT=Path(__file__).resolve().parents[2]
MODALITY={'Text':'#4C78A8','Audio':'#E28E2C','Vision':'#59A14F'}
CLASS={'Negative':'#647A9B','Neutral':'#C5A45F','Positive':'#69A490'}
MODEL={'M1':'#697782','M2':'#9AA2A9','M3':'#826AA6','M4':'#515A63'}
MARKERS={'M1':'o','M2':'s','M3':'D','M4':'^'}
METRIC={'Macro-F1':'#826AA6','Neutral Recall':'#4C78A8','Positive Recall':'#E28E2C','MAE':'#826AA6'}
FUSION='#826AA6';WARNING='#BD796F';BASELINE='#89919A';INK='#343B43'
WIDTH_CM=16.8;DPI=600
def apply_style():
 import sys
 sys.path.insert(0,str(ROOT/'figure_sources/picture'))
 from q3_plot_style import apply_style as common_style
 return common_style()
def export(fig,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 # The manuscript delivery uses raster images only.  Keep one deterministic
 # export path so regenerated figures cannot reintroduce vector assets.
 fig.savefig(path.with_suffix('.png'),dpi=DPI,facecolor='white')
 fig.savefig(path.parent/(path.name+'_preview.png'),dpi=180,facecolor='white')
