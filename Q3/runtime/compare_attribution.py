"""Compare fresh full attribution tables to the frozen Q3 reference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def compare(output,reference=None):
    output=Path(output)
    reference=Path(reference) if reference else Path(__file__).resolve().parents[1]/'outputs_q3_final/attribution_crosscheck'
    tables={}
    names=['valid_attribution.csv','valid_coalitions.csv','valid_ig_positions.csv','valid_ig_windows.csv',
           'attachment4_attribution.csv','attachment4_coalitions.csv','attachment4_ig_positions.csv','attachment4_ig_windows.csv','attachment4_results_enhanced.csv']
    for name in names:
        a=pd.read_csv(reference/name,dtype=str,keep_default_na=False)
        b=pd.read_csv(output/name,dtype=str,keep_default_na=False)
        assert set(a.columns)==set(b.columns) and len(a)==len(b),name
        b=b[a.columns];maximum=0.;differences={}
        for col in a:
            if a[col].equals(b[col]):continue
            try:
                x=pd.to_numeric(a[col].replace('',np.nan));y=pd.to_numeric(b[col].replace('',np.nan))
                assert np.array_equal(np.isnan(x),np.isnan(y))
                valid=~np.isnan(x);delta=float(np.max(abs(x[valid]-y[valid]))) if valid.any() else 0.
                maximum=max(maximum,delta)
                if not np.allclose(x[valid],y[valid],atol=2e-6,rtol=0):differences[col]={'max_abs':delta}
            except (ValueError,TypeError,AssertionError):
                differences[col]={'changed_rows':int((a[col]!=b[col]).sum())}
        tables[name]={'rows':len(a),'columns':len(a.columns),'exact_cell_strings':a.equals(b),
                      'maximum_numeric_difference':maximum,'differences':differences}
    report={'reference':str(reference),'actual':str(output),'numeric_atol':2e-6,'numeric_rtol':0,
            'status':'passed' if all(not v['differences'] for v in tables.values()) else 'differences_detected','tables':tables}
    (output/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf-8')
    if report['status']!='passed':raise ValueError(f'Attribution differs; see {output / "comparison.json"}')
    return report
