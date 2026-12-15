"""Build the technical release note from the locked arrays and full search log."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .pipeline import SUMMARY,PRED,GRID,LIVE,PREV,LOCK,SHA23,digest,ROOT,DUAL,UNIFIED,HALF,LATE
from src.session23.report import table

REPLAY='uv run --offline --no-sync python main.py --mode evaluate --config configs/session24_last_dance.yaml --profile laptop --seed 42'
HISTORY={'S13H':[.66876,.83286,None,.62787,.60230,1.12461],
    'S16H':[.66810,.83171,.59717,.63299,.60814,1.12571],
    'S21P':[.66732,.83778,.59735,.62942,.60445,1.11974],
    'S23':[.66842,.8284034962493496,.5997388091922832,.628191225,.60304,1.1366132686]}
FAMILIES={DUAL:'Dual',UNIFIED:'Unified',HALF:'50/50',LATE:'Late'}
NAMES={'ce':'BGE reranker v2 M3','bge':'BGE-large','specter':'SPECTER2'}
METRICS=['auc','cond','mean','p10','cal_ll']
FIG1='fig1_session24_final_3world_fusion_and_llrd.png'
FIG2='fig2_session24_24session_progression_and_private_lb.png'
BOOK='session24_last_dance_final_audit.xlsx'

def short(k):
    family,*tail=k.split('__')
    return ' · '.join([FAMILIES[family],*tail])

def values(row):
    return [row.get(k) for k in METRICS]

def boundary(z,a):
    ids=z['test_ids']
    p,g=z['test'][:,:2].T
    df=pd.DataFrame(dict(id=ids,venue=z['venue_test'],worth=p,gain=g,mu=p*g,
        sigma=z['sigma_test'],utility=z['utility'],margin=z['utility']-a['cutoff'],
        priority=z['priority'],header=z['force_zero_test']))
    df['rank']=df.priority.rank(ascending=False,method='min').where(df.priority>0)
    df['old']=pd.read_csv(PREV).priority.values>0
    return df

def write():
    a=json.loads(SUMMARY.read_bytes())
    z=np.load(PRED)
    f=a['forensic']
    b=a['best']
    assert digest(LIVE.read_bytes())==digest(LOCK.read_bytes())==a['sha256']
    grid=pd.read_csv(GRID)
    comp=a['diversity']
    alt=a['recommended'][1]
    runlog=ROOT/'verification.json'
    verification=json.loads(runlog.read_bytes()) if runlog.exists() else {}
    old=pd.read_csv(PREV)
    oldrank=old.priority.rank(ascending=False,method='min')
    df=boundary(z,a)
    names=pd.read_csv('data/raw/train.csv')
    titles=next(k for k in names.columns if k.lower()=='title')
    examples=names.set_index('id')[titles]
    y=z['y_ge']
    p=z['oof'][:,0]
    h=['Mô hình','AUC','ρ dương','Mean 298','P10','CalLL']
    low,high=a['boundary']
    lines=[
        '# Session 24 · Tệp nộp cuối của CO3029',
        f"**[{LIVE.name}](../{LIVE.as_posix()})** giữ **{f['kept']}/596** bài ({f['pct']:.2f}%). "
        f"Chọn **S24 và {alt}** trong hai ô Final Submissions. Điểm Public và Private của S24 chưa được cung cấp. "
        'Các số đo CV dưới đây dùng nhãn train. Mục tiêu 0,672 chưa được xác nhận.',
        f"SHA-256 của [bản khóa](../{LOCK.as_posix()}) là \x60{a['sha256']}\x60.",
        f"**{short(b['model'])}** đạt AUC {b['auc']:.6f}, ρ dương {b['cond']:.6f}, Mean {b['mean']:.6f}, "
        f"P10 {b['p10']:.6f} và CalLL {b['cal_ll']:.6f}. So với S23, chênh lệch lần lượt là "
        +', '.join(f'{v-r:+.6f}' for v,r in zip(values(b),HISTORY['S23'][1:]))+'. CalLL thấp hơn là tốt hơn.',
        '## 1. Thiết kế và quy trình',
        'Nhà nghiên cứu cần đọc sớm các bài có ích và vẫn bao phủ đủ chủ đề. Hệ thống ước lượng xác suất p của nhãn trên 1 và lợi ích g có điều kiện trên nhóm đó. '
        'Kỳ vọng μ = p × g xác định thứ tự. Điểm HarmonicDCG là 2QR/(Q+R), với Q là lợi ích chiết khấu trung bình trên bài giữ lại và R là độ phủ các bài có nhãn trên 1.',
        'Mỗi lượt lấy 596 trong 1.781 bài có nhãn với ID từ 713, chọn một lần rồi chia thành hai nửa rời nhau, mỗi nửa 298 bài. '
        'Cả lưới dùng chung 1.000 lượt với seed 42. Mean và P10 được tính trên 2.000 nửa. Các lượt dùng lại bài nên không phải 2.000 mẫu thống kê độc lập.',
        '### WP1 · Huấn luyện toàn bộ encoder',
        'Giữ nguyên thẻ rich_v4_s23, gồm tiêu đề, hội nghị, năm, mục xuất bản, số trang, arXiv, tác giả và đơn vị, chủ đề, từ khóa, tóm tắt, trích dẫn và mở đầu. '
        'Reranker ghép truy vấn tương phản theo hội nghị từ tập huấn luyện với thẻ, giới hạn 768 token và chỉ cắt vế hai. Hai bi-encoder dùng 512 token. '
        'Mỗi lần đổi nhãn tập giữ lại, truy vấn vẫn trùng khớp.',
        'Tất cả lớp và embedding nhận gradient. AdamW dùng hệ số giảm theo lớp 0,92, tốc độ đỉnh 1,5×10⁻⁵ cho BGE và 2,5×10⁻⁵ cho SPECTER2, '
        'đầu dự đoán 1,5×10⁻⁴, weight decay 0,02, warmup 10% rồi cosine, bfloat16 và dropout 5 lần. Sau 4 epoch, lấy trung bình hai checkpoint có loss huấn luyện thấp nhất. '
        'Hàm mất mát gồm 50% focal (γ = 1,5), 25% biên AUC theo cặp, 15% Huber chỉ trên nhãn dương và 10% cross-entropy thứ bậc.',
        'Điều kiện đi tiếp ở fold 0 là AUC ≥ 0,780. Điều kiện vào nhóm trộn là AUC toàn bộ năm fold ≥ 0,785. Số giây cộng các lượt chạy thực tế, gồm cả kiểm tra tác giả khi có. VRAM ghi theo đỉnh bộ nhớ PyTorch cấp phát.',
        table(['Encoder','Fold 0','AUC 5F','ρ dương','Mean','P10','CalLL','GiB','Giây','Kết luận'],
              [[NAMES[k],r['pilot'],*values(r.get('full',{})),round(r['peak'],2),round(r['wall']),r['decision']]
               for k,r in a['models'].items()]),
        table(['Encoder','Seed','AUC','ρ dương','Mean','P10','CalLL'],
              [[NAMES[k],seed,*values(row)] for k,r in a['models'].items() for seed,row in
               [*r['seeds'].items(),*([('L2 tác giả',r['author'])] if 'author' in r else [])]]),
        'S23 chỉ cập nhật hai lớp trên cùng. S24 cũng thay tập giữ lại, chiều dài biểu diễn qua các lớp và loss, nên chênh lệch không thể quy hoàn toàn cho việc mở khóa các lớp.',
        '### WP2 · Kiểm định độc lập',
        'Mỗi fold mới ghép đúng hai fold S23 liền kề. Dự đoán 10-fold cũ có thể đã học từ nửa còn lại của cặp. Vì vậy, kiểm định nghiêm ngặt huấn luyện lại cả bảy họ mô hình S23 sau khi loại toàn bộ cặp. '
        'Các đặc trưng có nhãn dùng 5 fold bên trong, loại đồng thời nhóm kiểm định và nhóm đang mã hóa. Các phép kiểm tra đổi nhãn và tách nhóm trùng lặp được lưu cùng kết quả. '
        'Các hàng strict dùng cùng chính sách 328 bài với γ = 0,628. Tổ hợp kiểm định dùng trung bình logit có trọng số bằng nhau, không học từ nhãn của fold ngoài.',
        table(h,[[k,*values(v)] for k,v in a['strict'].items()]),
        'L2 tách liên thông tác giả theo OpenAlex, sau đó dùng S2 hoặc tên chuẩn hóa khi thiếu định danh. '
        'Các hàng author chỉ gồm mô hình có dự đoán đúng các fold tác giả này. Không suy diễn L2 của cả tổ hợp lịch sử từ điểm đó.',
        '### WP3 · Trộn muộn và chọn bài',
        'Nguồn thứ nhất gồm hai đầu dự đoán sạch của S23. Nguồn thứ hai là các encoder S24 đạt cả hai ngưỡng. '
        'Nguồn thứ ba gồm năm encoder lịch sử, Dense, CatBoost ordinal, LightGBM định tuyến theo miền và TabICL. Đã chạy cả phương án có và không có TabICL Stage‑2. '
        'Nhánh trộn ít trọng số dùng S21 Stage‑1 + TabICL được tái tạo riêng, S23 mixed_dual, S23 clean_dual và nhóm encoder mới nếu đủ điều kiện. '
        'S16H có mô hình cây phần dư Stage‑2 nên chỉ được dùng đối chiếu. Không dùng đặc trưng rubric S22, LLM sinh nội dung, dịch vụ mạng hay nhãn test.',
        'Dual dùng Caruana và logistic L2 cho p, hồi quy có điều chuẩn kết hợp tương quan thứ hạng và MSE cho g. Unified trộn đều Caruana và logistic đa lớp trong không gian logit. '
        '50/50 lấy trung bình logit của hai nhánh. Late tìm trọng số lồi trong các phần huấn luyện. Các biến thể clean và mixed co kết quả về đầu S23 tương ứng theo cùng một tỷ lệ cho mọi bài. '
        'Hậu tố 20 nghĩa là 20%. Mức co clean là 10, 15, 20, 25 hoặc 30%. Mức co mixed là 25, 40, 55, 70 hoặc 80%. '
        'Sau thử nghiệm seed 42 không có tệp hợp lệ, chúng tôi mở rộng lưới trọng số chung và giữ nguyên các ngưỡng. '
        'F25 hoặc F50 là tỷ trọng 25% hoặc 50% của phép trộn đã thêm encoder mới, phần còn lại dùng mô hình đối chứng cùng kiến trúc. '
        'Sau đó trộn logit với S23 unified sạch (C15, C20, C25) hoặc mixed (M40, M50, M60) theo phần trăm ghi ở cuối. '
        'Các thử nghiệm này dùng cùng dự đoán kiểm định, nên kết quả lựa chọn có thể thiên lệch lạc quan.',
        'Năm fold ngoài được giữ riêng trong khi huấn luyện tầng trộn. Dự đoán ngoài mẫu của năm fold trong dùng để hiệu chỉnh nhiệt độ và độ lệch lớp. '
        'Hiệu chỉnh Bayesian theo năm chỉ tác động LPNMR. Kiểm tra đổi nhãn áp dụng cho tầng trộn khi giữ nguyên dự đoán cơ sở. '
        'Các nguồn lịch sử được tạo trên những cách chia khác nhau và có thể đã học từ dòng khác trong fold ngoài. Vì vậy đây là **mixed-fold**, không phải đánh giá sạch của toàn bộ pipeline.',
        f"Δ OOF = {a['delta_oof']:.1f}. Δ ngoài LPNMR = {a['non_lpnmr_max_abs_diff']:.1f}. "
        f"Tỷ trọng GBDT Stage‑2 lịch sử bằng 0. Cận trên tỷ trọng Stage‑2 của phương án chọn là {b['share']:.2%}, đã tính phần gián tiếp của S23.",
        f"Xét {a['grid_count']:,} cấu hình, có {a['eligible']:,} cấu hình đạt mọi điều kiện. Cực đại hóa Mean + 0,50 × P10 + 0,45 × AUC + 0,35 × ρ dương − 0,55 × CalLL. Điểm được chọn là {b['score']:.6f}.",
        '## 2. Kết quả và giới hạn',
        table(['Phiên','Public',*h[1:]],[[k,*v] for k,v in HISTORY.items()]+[['S24',None,*values(b)]]),
        'Điểm lịch sử lấy từ hồ sơ dự án và xác nhận S23 của nhóm. Cách chia và chính sách giữ bài của các phiên khác nhau. '
        'Điểm S24 là ước lượng sau khi chọn trên cùng lưới CV. Chênh lệch nhỏ có thể đảo chiều trên 298 bài ẩn.',
        table([*h,'Điểm','Đủ điều kiện'],[[short(r['model']),*values(r),r['score'],'Có' if r['guards'] and r['improved'] else 'Không']
              for fam in a['architecture'].values() for r in [fam['top']]+([fam['valid']] if fam['valid'] and fam['top']!=fam['valid'] else [])]),
        'Mỗi họ có một dòng tốt nhất theo mục tiêu và thêm dòng tốt nhất hợp lệ nếu khác. Lưới đầy đủ có cả các cấu hình bị loại. Không điều chỉnh thủ công hạng của bài nào.',
        table(h,[[short(k),*values(group.sort_values('score').iloc[-1])] for k,group in grid.groupby('model')
                 if k.endswith(('__stage1','__tab2'))]),
        '![Kết quả huấn luyện và kiểm định các nguồn](figures/'+FIG1+')',
        '## 3. Sai số và vùng biên',
        'Độ bất đồng σ là độ lệch chuẩn tổng thể của p từ LightGBM 2, XGBoost 2, CatBoost 1, Kernel 2, MLP 2, TabICL 2 và kernel tương phản. '
        'Tính riêng 1.781 giá trị ngoài mẫu và 596 giá trị test. Bất đồng giữa mô hình không đo được toàn bộ bất định của nhãn.',
        f"Với p trong [0,48, 0,65], trung vị σ là {a['sigma_median']:.5f}. Nhóm thấp có {low['n']} bài, tỷ lệ dương {low['worth']:.2%}. Nhóm cao có {high['n']} bài, tỷ lệ dương {high['worth']:.2%}.",
        'Quy tắc chọn là U = μ + γ × (p đã điều chỉnh − λσ). Lưới dùng γ ∈ {0, 0,35, 0,628, 0,80}, λ ∈ {0, 0,10, 0,20}, α ∈ {0, 0,15, 0,25} và k từ 325 đến 332. '
        'α điều chỉnh logit theo chênh lệch tỷ lệ dương từng hội nghị, dùng tỷ lệ của phần train tương ứng. Các bài được chọn luôn xếp theo 10μ gốc.',
        f"Phương án cuối dùng γ = {b['gamma']}, λ = {b['penalty']}, α = {b['alpha']}, k = {b['k']}. Ngưỡng U là {a['cutoff']:.6f}.",
        table(['λ','Mean cố định','P10 cố định','Mean tối ưu lại','P10 tối ưu lại','γ mới','α mới','k mới'],
            [[r['penalty'],r['mean'],r['p10'],*[s.get(k) for k in ('mean','p10','gamma','alpha','k')]]
             for r,s in zip(a['fixed_penalty'],[u or {} for u in a['reoptimized_penalty']])]),
        ('Khi γ = 0, cả λ lẫn α đều không ảnh hưởng đến tập chọn. ' if b['gamma']==0 else '')+
        'Bảng so sánh giữ cố định các tham số còn lại và thử tối ưu lại trong cùng mô hình. Không áp dụng phạt chỉ vì kỳ vọng nó sẽ có lợi.',
        '### Trường hợp nhầm lẫn trên train',
        table(['Loại','ID','Nhãn','p','σ','Tiêu đề'],[[label,z['ids_ge'][i],y[i],p[i],z['sigma'][i],examples.loc[z['ids_ge'][i]]]
            for label,idx in [('FP',np.where(y==1,-p,np.inf).argsort()[:5]),('FN',np.where(y>=4,p,np.inf).argsort()[:5])] for i in idx]),
        '### Trường hợp sát ngưỡng',
        'Các hàng này chỉ có dự đoán. Không gán nhãn đúng sai và không sửa điểm theo ID.',
        table(['ID','Hội nghị','p','g','σ','U − ngưỡng','Hạng'],
          [[r.id,r.venue,r.worth,r.gain,r.sigma,r.margin,int(r.rank) if pd.notna(r.rank) else None]
          for r in df.loc[df.margin.abs().nsmallest(10).index].itertuples()]),
        '## 4. Tệp nộp và hai lựa chọn Private',
        'Đủ 596 ID theo đúng mẫu, mọi điểm không âm và hữu hạn, 16/16 tiêu đề đầu mục bằng 0.',
        table(['Hội nghị','Giữ','Tổng','Tỷ lệ'],[[k,n,int((df.venue==k).sum()),f'{n/(df.venue==k).sum():.2%}'] for k,n in f['by_venue'].items()]),
        table(['Đối chiếu','ρ toàn bộ','ρ cùng giữ','Cùng giữ','Thêm','Bỏ','Khác biệt'],[
            [k,r['spearman'],r['shared_spearman'],r['common'],len(r['added']),len(r['dropped']),r['changes']] for k,r in comp.items()]),
        f"**Đánh dấu S24 và {alt} ({HISTORY[alt][0]:.5f}).** Trong hai tệp thuần không dùng mô hình sinh đã chấm, {alt} cho độ khác biệt tập giữ lớn hơn hoặc ít tương quan hơn khi bằng nhau. "
        'Đây là cách đa dạng hóa rủi ro ở vùng biên, không bảo đảm điểm Private cao nhất. S13H dùng mô hình sinh nên chỉ làm mốc lịch sử. Các hệ số toàn bộ dùng hạng trung bình cho các điểm 0 đồng hạng.',
        '![Tiến trình, hạng theo dõi và đa dạng hai lựa chọn](figures/'+FIG2+')',
        '## 5. Tái lập ngoại tuyến',
        'Chạy tại thư mục gốc với môi trường đã cài theo uv.lock. Chế độ evaluate tính lại tập giữ và thứ tự từ xác suất đã lưu, kiểm tra hợp đồng dữ liệu và đối chiếu SHA-256. Không cần chạy huấn luyện.',
        '\x60\x60\x60powershell\n$env:HF_HUB_OFFLINE="1"\n$env:GEMINI_API_KEY=""\n$env:OPENAI_API_KEY=""\n'+REPLAY+'\n\x60\x60\x60',
        f"Bản S23 đã khóa có SHA-256 \x60{SHA23}\x60. "
        +('Đã xác nhận trùng từng byte trên CPU ngoại tuyến.' if verification.get('replay')==a['sha256'] else 'Mã kiểm thử tái lập có trong thư mục tests.'),
        '[Tóm tắt](../artifacts/session24_last_dance/ensemble_summary_s24.json) · [Dự đoán](../artifacts/session24_last_dance/oof_and_test_predictions_s24.npz) · [Lưới](../artifacts/session24_last_dance/grid_s24.csv) · [Bảng kiểm định](tables/'+BOOK+') · [Kiểm thử](../tests/test_session24_last_dance_final.py)',
        '## [REPORT_TODO_DEC22] · Hạn LMS 22/12/2026',
        '- [ ] Điền [CẦN ĐIỀN tên nhóm Kaggle], họ tên, MSSV, đóng góp từng thành viên, mã và giờ nộp hai tệp đã chọn, điểm Public S24, điểm Private và hạng cuối. Ghi rõ ngày khóa Kaggle 15/12.',
        '- [ ] Cập nhật tiêu đề, phụ đề, tóm tắt, mục 7Q về S23, 7R về S24 và mục 8 về tái lập trong REPORT.md. Soát bảy tiêu chí của [Rules.txt](../docs/specs/Rules.txt), bốn phương pháp CO3029 và các thử nghiệm thất bại.',
        '- [ ] Ghép [SESSION23.md](SESSION23.md), báo cáo này, hai hình 300 DPI, bảng Excel năm trang, lưới, NPZ, JSON, mã băm CSV khóa và kết quả kiểm thử. Nêu rõ giới hạn của mixed-fold và L2.',
        '- [ ] Điền URL GitHub và mã commit nguồn lấy từ `git rev-parse HEAD`. Kiểm tra mã, uv.lock, cấu hình, dữ liệu được phép chia sẻ và hai tệp tái lập từ bản clone sạch.',
        '- [ ] Dựng lại REPORT.pdf từ REPORT.md, kiểm tra ảnh, bảng, phông chữ, liên kết và mã băm. Đẩy bản báo cáo lên GitHub và nộp LMS trước hạn 22/12/2026.'
    ]
    if 'no_ft' in a:
        lines.insert(lines.index('## 3. Sai số và vùng biên'),table(h,[
            ['Đối chứng không thêm encoder S24',*values(a['no_ft'])],['Tổ hợp cuối',*values(b)]]))
        lines.insert(lines.index('## 3. Sai số và vùng biên'),
            f"Điểm tổng hợp của đối chứng là {a['no_ft']['score']:.6f}, chênh lệch so với tệp khóa là {a['no_ft']['score']-b['score']:+.6f}. "
            "Đối chứng nằm ngoài lưới chọn ba nguồn. Kết quả này chưa cho thấy việc thêm encoder mới cải thiện điểm tổng hợp. "
            "F25M50 trộn logit của Unified có encoder mới (12,5%), Unified đối chứng (37,5%) và S23 mixed_unified (50%).")
    if verification.get('pytest'):
        lines.insert(lines.index('## [REPORT_TODO_DEC22] · Hạn LMS 22/12/2026'),
                     'Kết quả kiểm thử toàn dự án gồm '+verification['pytest']+'.')
    Path('reports/SESSION24.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__': write()
