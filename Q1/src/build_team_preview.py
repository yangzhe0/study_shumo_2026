"""Build a three-question review PDF with generated Q1 refs, without rewriting Q2/Q3."""
from pathlib import Path
import hashlib, json, re, subprocess
ROOT=Path(__file__).resolve().parents[1]
LATEX=ROOT.parent/'latex'
OUT=LATEX/'generated_q1_review'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    main=(LATEX/'main.tex').read_text('utf-8')
    sources={f'sections/q{i}.tex':(LATEX/f'sections/q{i}.tex').read_text('utf-8') for i in [2,3]}
    all_bibs=[];bodies={}
    for name,source in sources.items():
        blocks=re.findall(r'\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}',source,re.S)
        all_bibs+=blocks
        bodies[name]=re.sub(r'\\begin\{thebibliography\}\{[^}]*\}.*?\\end\{thebibliography\}','',source,flags=re.S)
    q1=(ROOT/'paper/latex/merge/q1.tex').read_text('utf-8')
    q1bib=(ROOT/'paper/latex/merge/q1_bibitems.tex').read_text('utf-8')
    entries={}
    for block in [q1bib,*all_bibs]:
        for match in re.finditer(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\Z)',block,re.S):
            entries[match[1]]=match[2].strip()
    # One reference entry per work. Q3 already cites the same BERT paper.
    alias={'devlin2019bert':'q1:devlin2019bert'}
    for name,body in bodies.items():
        for old,new in alias.items():body=body.replace('\\cite{'+old+'}','\\cite{'+new+'}')
        bodies[name]=body
    combined=q1+'\n'+'\n'.join(bodies.values())
    order=[]
    for block in re.findall(r'\\cite(?:\[[^\]]*\])?\{([^}]+)\}',combined):
        for key in block.split(','):
            key=key.strip()
            if key not in order:order.append(key)
    if missing:=set(order)-set(entries):raise ValueError(f'Missing team bibliography entries: {missing}')
    bibliography='\\begin{thebibliography}{99}\n'+'\n\n'.join('\\bibitem{'+key+'} '+entries[key] for key in order)+'\n\\end{thebibliography}\n'
    for i in [2,3]:
        (OUT/f'q{i}_body.tex').write_text(bodies[f'sections/q{i}.tex'],'utf-8')
        main=main.replace('\\input{sections/q'+str(i)+'}','\\input{generated_q1_review/q'+str(i)+'_body}')
    main=main.replace('\\input{sections/q1}','\\input{../Q1/paper/latex/merge/q1.tex}')
    main=main.replace('\\end{document}','\\clearpage\n\\input{generated_q1_review/references}\n\\end{document}')
    (OUT/'references.tex').write_text(bibliography,'utf-8')
    (LATEX/'main_q1_checked.tex').write_text(main,'utf-8')
    for i in range(3):
        p=subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory=generated_q1_review','main_q1_checked.tex'],cwd=LATEX,capture_output=True)
        (OUT/f'compile_{i+1}.log').write_bytes(p.stdout+p.stderr)
        if p.returncode:raise RuntimeError(p.stdout.decode('utf-8','replace')[-3500:])
    log=(OUT/'main_q1_checked.log').read_text('utf-8','replace')
    if 'undefined references' in log or re.search(r'Citation.*undefined',log):raise RuntimeError('Unresolved reference in compiled team preview')
    (OUT/'build.json').write_text(json.dumps(dict(citations=order,source_sha256={name:hashlib.sha256(source.encode()).hexdigest() for name,source in sources.items()},q1_sha256=hashlib.sha256(q1.encode()).hexdigest(),scope='Q1 references repaired in a review build; original shared main and Q2/Q3 source are unchanged'),ensure_ascii=False,indent=2),'utf-8')
    print(OUT/'main_q1_checked.pdf')

if __name__=='__main__':main()
