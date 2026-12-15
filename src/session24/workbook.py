"""Build five audit sheets and recalculate them using a private LibreOffice profile."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl as xl
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter as letter
from openpyxl.formatting.rule import ColorScaleRule
from .report import BOOK,HISTORY,NAMES,values,short,boundary
from .figures import PUBLIC
from .pipeline import SUMMARY,PRED,GRID,PREV

SHEETS=['Executive_Progression','WP1_LLRD_Encoders','WP3_Grand_Fusion_Grid',
        'Boundary_Uncertainty_Audit','Forensics_and_PrivateLB_2Slot']
NAVY='19354F'
TEAL='006F68'
WHITE='FFFFFF'
FONT=Font(name='Arial',size=10,color=NAVY)
BOLD=Font(name='Arial',size=10,color=WHITE,bold=True)
FACET=Font(name='Arial',size=11,color=TEAL,bold=True)
FLOAT='0.00000;[Red](0.00000);0.00000'
def fill(c): return PatternFill('solid',fgColor=c)

def sheet(wb,i,title,subtitle,widths):
    ws=wb.create_sheet(SHEETS[i])
    ws.sheet_view.showGridLines=False
    ws.sheet_view.zoomScale=85
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.sheet_properties.tabColor=TEAL if i in (0,4) else '3874A5'
    ws.sheet_properties.outlinePr.summaryBelow=False
    ws.page_setup.orientation='landscape'
    ws.page_setup.fitToWidth=1
    ws.page_setup.fitToHeight=0
    for j,w in enumerate(widths,1): ws.column_dimensions[letter(j)].width=w
    for idx,t,c,h in [(1,title,NAVY,34),(2,subtitle,'E5F3F0',29)]:
        ws.merge_cells(start_row=idx,start_column=1,end_row=idx,end_column=len(widths))
        cell=ws.cell(idx,1,t)
        cell.fill=fill(c)
        cell.font=Font(name='Arial',size=15,color=WHITE,bold=True) if idx==1 else FACET
        cell.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
        ws.row_dimensions[idx].height=h
    ws.freeze_panes='B5'
    return ws

def row(ws,i,items,header=False,highlight=False):
    for j,v in enumerate(items,1):
        if isinstance(v,np.generic): v=v.item()
        if isinstance(v,float) and not np.isfinite(v): v=None
        c=ws.cell(i,j,v)
        c.font=BOLD if header else FONT
        if header or highlight or i%2==0:
            c.fill=fill(TEAL if header else ('CEF1E8' if highlight else 'EFF4F7'))
        if header: c.alignment=Alignment(vertical='center',wrap_text=True)
        if not header and (isinstance(v,float) or c.data_type=='f'): c.number_format=FLOAT
    ws.row_dimensions[i].height=30 if header else 17

def recalculate(file):
    program=shutil.which('soffice') or shutil.which('libreoffice')
    if not program and os.getenv('ProgramFiles'):
        program=str(Path(os.environ['ProgramFiles'])/'LibreOffice/program/soffice.exe')
    if not program: raise RuntimeError('LibreOffice required to cache workbook formulas')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        subprocess.run([program,'-env:UserInstallation='+(p/'profile').as_uri(),'--headless',
            '--convert-to','xlsx','--outdir',tmp,str(file.resolve())],check=True,timeout=240)
        converted=p/file.name
        if not converted.is_file(): raise RuntimeError('Recalculation failed')
        shutil.copyfile(converted,file)

def build():
    a=json.loads(SUMMARY.read_bytes())
    z=np.load(PRED)
    b=a['best']
    output=Path('reports/tables')/BOOK
    output.parent.mkdir(exist_ok=True,parents=True)
    book=xl.Workbook()
    book.remove(book.active)
    ws=sheet(book,0,'01    /    Final submission and historical results',
        'Source  •  Session logs, archived scores and ensemble_summary_s24.json. Blank cells indicate unreported results. CV protocols differ.',
        [18,15,15,15,15,15,15,41])
    h=['Run','Public','AUC','Positive ρ','Mean 298','P10','CalLL','Validation']
    row(ws,4,h,True)
    for i,(label,r) in enumerate(HISTORY.items(),5): row(ws,i,[label,*r,'Historical' if label!='S23' else 'Mixed OOF'])
    row(ws,9,['S24',None,*values(b),'Nested mixed OOF'],highlight=True)
    row(ws,10,['Δ vs S23',None,*[f'={c}9-{c}8' for c in 'CDEFG'],'Lower CalLL is better'])
    row(ws,12,['Session','Best Public','Note'],True)
    for i,s in enumerate(sorted(set(range(1,25))|set(PUBLIC)),13):
        row(ws,i,[f'S{s}',PUBLIC.get(s),'Pending' if s==24 else ('Recorded' if s in PUBLIC else 'No separate score')])
    line=ws.max_row+2
    row(ws,line,['SHA-256',a['sha256']])
    row(ws,line+1,['Model',short(b['model'])])
    row(ws,line+2,['Slots',' + '.join(a['recommended'])])
    ws=sheet(book,1,'02    /    All-layer training audit',
        'Source  •  Local full-depth fold files. Fold 0 requires AUC ≥ 0.780. Five paired validation folds require AUC ≥ 0.785.',
        [26,16,14,15,15,15,15,15,15,16,16,20])
    row(ws,4,['Encoder','Fold 0','Full AUC','Positive ρ','Mean 298','P10','CalLL','GiB peak','Seconds','Seeds','L2 AUC','Decision'],True)
    jobs=[]
    for i,(key,info) in enumerate(a['models'].items(),5):
        jobs.extend(info['jobs'])
        row(ws,i,[NAMES[key],info['pilot'],*values(info.get('full',{})),info['peak'],round(info['wall']),
                  ', '.join(info['seeds']) or 'Pilot',info.get('author',{}).get('auc'),
                  f'=IF(B{i}<0.78,"Stop",IF(C{i}>=0.785,"Admit","Exclude"))'],highlight=info['admitted'])
    row(ws,9,['Encoder','Fold','Seed','AUC','Blocks','Parameters','GiB peak','Seconds','Epoch 1','Epoch 2','Epoch 3','Epoch 4'],True)
    for i,r in enumerate(jobs,10):
        row(ws,i,[NAMES[r['name']],r['key'],r['seed'],r['auc'],r['blocks'],r['trainable'],r['peak_gib'],round(r['seconds']),*r['losses']])
    ws.auto_filter.ref=f'A9:L{ws.max_row}'
    ws.freeze_panes='C10'
    grid=pd.read_csv(GRID).sort_values(['guards','improved','score'],ascending=False)
    ws=sheet(book,2,'03    /    Full selection grid',
        'Source  •  grid_s24.csv. Objective weights follow the Session 24 specification. Only rows clearing both gates can win. First sort is by eligibility, then by score.',
        [39,11,11,11,9,13,13,13,13,13,13,13,14,14,14,14])
    row(ws,4,['Model','γ','λ','α','Kept','Mean','P10','AUC','Positive ρ','CalLL','Score','S2 bound','File guards','Beats S23','Eligible','Selected'],True)
    for i,r in enumerate(grid.itertuples(index=False),5):
        chosen=r.model==b['model'] and (r.gamma,r.penalty,r.alpha,r.k)==(b['gamma'],b['penalty'],b['alpha'],b['k'])
        row(ws,i,[short(r.model),r.gamma,r.penalty,r.alpha,r.k,r.mean,r.p10,r.auc,r.cond,r.cal_ll,
                  f'=F{i}+0.50*G{i}+0.45*H{i}+0.35*I{i}-0.55*J{i}',r.share,r.guards,r.improved,
                  f'=AND(M{i},N{i})','Winner' if chosen else None],highlight=chosen)
    ws.auto_filter.ref=f'A4:P{ws.max_row}'
    ws.conditional_formatting.add(f'K5:K{ws.max_row}',ColorScaleRule(start_type='min',start_color='FAE1CB',
            mid_type='percentile',mid_value=50,mid_color='F7F9FB',end_type='max',end_color='8ED1BA'))
    ws=sheet(book,3,'04    /    The selection boundary',
        'Source  •  oof_and_test_predictions_s24.npz. Rows closest to the cutoff appear first. Header exclusions and utility affect membership. Priority uses unshifted μ.',
        [12,13,14,14,14,14,14,14,14,14,13,13,14,14])
    row(ws,4,['ID','Venue','Worth p','Gain g','μ','σ','Utility','Cutoff','Margin','Header','Kept S23','Kept S24','Priority','Rank'],True)
    df=boundary(z,a)
    for i,r in enumerate(df.sort_values('margin',key=lambda x:x.abs()).itertuples(),5):
        row(ws,i,[r.id,r.venue,r.worth,r.gain,f'=C{i}*D{i}',r.sigma,r.utility,a['cutoff'],f'=G{i}-H{i}',
                r.header,r.old,f'=AND(NOT(J{i}),G{i}>=H{i})',f'=IF(L{i},10*E{i},0)',int(r.rank) if pd.notna(r.rank) else None])
    ws.auto_filter.ref='A4:N600'
    ws=sheet(book,4,'05    /    File checks and private leaderboard selection',
        'Source  •  Locked submission archives. Correlations include all tied zero priorities. The two choices balance validation quality and different membership.',
        [18,18,17,17,17,17,17,24])
    row(ws,4,['Archive','ρ all','ρ common','Common','Added','Dropped','Changed','Pair with S24'],True)
    for i,(k,r) in enumerate(a['diversity'].items(),5):
        row(ws,i,[k,r['spearman'],r['shared_spearman'],r['common'],len(r['added']),len(r['dropped']),
                  f'=E{i}+F{i}','Selected' if k in a['recommended'] else None])
        ws.cell(i,7).number_format='0'
    row(ws,10,['Venue','Kept','Available','Fraction'],True)
    for i,(k,kept) in enumerate(a['forensic']['by_venue'].items(),11):
        row(ws,i,[k,kept,int((df.venue==k).sum()),f'=B{i}/C{i}'])
        ws.cell(i,4).number_format='0.00%'
    row(ws,15,['Total','=SUM(B11:B14)','=SUM(C11:C14)','=B15/C15'],highlight=True)
    ws['B23'].number_format=ws['C23'].number_format='0'
    ws['D23'].number_format='0.00%'
    book.save(output)
    recalculate(output)
    verify(output)

def verify(output):
    a=json.loads(SUMMARY.read_bytes())
    b=a['best']
    f=xl.load_workbook(output,read_only=True)
    c=xl.load_workbook(output,read_only=True,data_only=True)
    assert f.sheetnames==c.sheetnames==SHEETS
    n=0
    for s in SHEETS:
        for row1,row2 in zip(f[s].iter_rows(),c[s].iter_rows(),strict=True):
            for u,v in zip(row1,row2,strict=True):
                assert v.data_type!='e'
                if u.data_type=='f':
                    n+=1
                    assert v.value is not None
    assert n>2*a['grid_count']
    assert c[SHEETS[4]]['B23'].value==b['k']
    assert abs(c[SHEETS[2]]['K5'].value-b['score'])<1.e-10
    expected=pd.read_csv('submissions/submission.csv').set_index('id').priority
    for data in c[SHEETS[3]].iter_rows(min_row=5,max_row=600,values_only=True):
        assert abs(data[12]-expected.loc[data[0]])<1.e-9
    print('Workbook verified',n,'formulas',flush=True)
    f.close()
    c.close()

if __name__=='__main__': build()
