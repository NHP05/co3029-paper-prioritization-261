"""Vietnamese audit and relative repository links."""
import json
from pathlib import Path
from .pipeline import SUMMARY,ROOT,LIVE,LOCK,digest

CMD="""$env:HF_HUB_OFFLINE="1"
$env:CUDA_VISIBLE_DEVICES="-1"
$env:GEMINI_API_KEY=""
$env:GOOGLE_API_KEY=""
$env:OPENAI_API_KEY=""
uv run --offline --no-sync python main.py --mode evaluate --config configs/session25_ld3.yaml --profile laptop --seed 42
if ($LASTEXITCODE) { throw "S25 replay failed" }
Get-FileHash submissions/submission.csv -Algorithm SHA256"""
METRICS=['auc','cond','mean','p10','cal_ll']
HEADER=['AUC','CondRho','Mean298','P10','CalLL']

def table(header,rows):
    def line(row):
        return '| '+' | '.join('—' if x is None else f'{x:.6f}' if isinstance(x,float) else str(x) for x in row)+' |'
    return '\n'.join([line(header),line(['---']*len(header)),*map(line,rows)])

def vals(r):
    return [r.get(k) for k in METRICS]

def weights(r):
    return ' / '.join(f'{w:.1%}' for w in r['weights'])

def sync(s):
    b=s['best']
    top=f"""## Session 25 · Last Dance 3

[Submission](submissions/submission.csv) · [Locked copy](submissions/archive/session25_ld3_final.csv) · [Audit](reports/SESSION25.md) · [Predictions](artifacts/session25_ld3/oof_and_test_predictions_s25.npz) · [Summary](artifacts/session25_ld3/ensemble_summary_s25.json)

**S25 {b['model']}** keeps {b['k']}/596. Mixed-fold AUC {b['auc']:.6f}, positive Spearman {b['cond']:.6f}, Mean298 {b['mean']:.6f}, P10 {b['p10']:.6f}, CalLL {b['cal_ll']:.6f}. Public score pending. S24 scored 0.66528, S23 scored 0.66842.

SHA-256 `{s['sha256']}`

From the repository root, install pinned Python 3.12 dependencies once with `uv sync --frozen`. Portable CPU replay uses the template, S16H, S23 and S24 archives, S25 configuration, summary and predictions. It recomputes the kept set and ranks without model weights or credentials.

```powershell
{CMD}
```

Run `uv run pytest -v tests/test_session25_ld3.py` in the complete experiment workspace. Full training uses `uv run --offline --no-sync python main.py --mode full --config configs/session25_ld3.yaml --profile auto --seed 42` in a fresh GPU shell with the historical caches and local SPECTER2, SciBERT and BGE-large weights. Use a separate training copy to preserve the published lock. See the audit for input dependencies and strict versus mixed validation.

## Session 24 · Archived experiment

[Archived S24](submissions/archive/session24_ld2_066528.csv) · [Audit](reports/SESSION24.md) · [Workbook](reports/tables/session24_last_dance_final_audit.xlsx)

Historical commands may replace the active CSV. Run them in a separate copy.

"""
    for name in ('README.md','Uptodate.md'):
        path=Path(name)
        doc=path.read_text(encoding='utf8')
        start=doc.index('## Session 25' if '## Session 25' in doc else '## Session 24')
        end=doc.index('### Sources and reproduction' if name=='README.md' else '## Session 23',start)
        path.write_text(doc[:start]+top+doc[end:].replace('Use the S24 replay above to restore it.','Use a separate copy for historical runs.'),encoding='utf8')

def write():
    s=json.loads(SUMMARY.read_bytes())
    assert digest(LIVE.read_bytes())==digest(LOCK.read_bytes())==s['sha256']
    t=s['training']
    c=s['comparison']
    b=s['best']
    win=b['model']
    audit=b['audit']
    rows=[]
    for k,r in t['models'].items():
        for seed,v in r['seeds'].items():
            rows.append([k+' '+seed,*vals(v)])
        if r['seeds']:
            rows.extend([[k+' thô',*vals(r['raw'])],[k+' tổng hợp',*vals(r['full'])],
                         [k+' L2 tác giả',*vals(r['author'])]])
    rows.extend([['S24 focal',*vals(t['strict']['paired']['focal'])],
                 ['75% mới + 25% focal',*vals(t['strict']['paired']['combo'])]])
    diag=[]
    for protocol,r in t['strict'].items():
        for label in ['base','new','AB_C','C_specter','C12','C12_low','C12_high','D','D12']:
            diag.append([protocol,label,*vals(r[label])])
    rows_cv=[]
    boundary=[]
    for k,r in c.items():
        rows_cv.append([k,*vals(r),weights(r),r['clean_min'],'Đạt' if r['eligible'] else 'Loại'])
        q=r['boundary']
        boundary.append([k,r['k'],q['S23']['flips'],q['S16H']['flips'],
            ', '.join(map(str,q['broke_both_drop'])) or '∅',', '.join(map(str,q['broke_both_keep'])) or '∅',
            r['flips_vs_best'],r['rho_vs_best']])
    for k in (['no_s25_ft'] if win=='C_specter' else ['no_s25_ft','no_specter']):
        rows_cv.append([win+' '+k,*vals(c[win][k]),None,None,'Đối chứng'])
    checks=ROOT/'verification.json'
    verification=json.loads(checks.read_bytes()) if checks.exists() else {}
    lines=[
        '# Session 25 · Last Dance 3',
        f"**{win}** giữ {b['k']}/596. [Tệp nộp](../submissions/submission.csv) và [bản khóa](../submissions/archive/session25_ld3_final.csv) có SHA-256 `{s['sha256']}`. Điểm Public LD3 chưa có.",
        'S24 đạt 0,66528, giảm 0,00314 so với S23. Chỉ từ điểm tổng hợp chưa thể kết luận bài nào làm thay đổi điểm. Không dùng điểm Public làm nhãn hoặc chỉnh riêng ID.',
        table(['Phiên',*HEADER],[['S23 mixed_unified',.828403,.599739,.628191,.603040,1.136613],
              ['S24 F25M50',.835221,.600685,.630679,.606100,1.122396],
              ['S25 '+win,*vals(b)]]),
        '## 1. Encoder khoa học',
        'Dùng nguyên rich_v4_s23 và năm cặp fold liền kề của S23. Kiểm tra nhóm trùng lặp, đổi nhãn rồi so thẻ. L2_true tách thành phần liên thông tác giả. Mở toàn bộ lớp, AdamW giảm theo lớp 0,92, bf16, 512 token, bốn epoch, dropout năm lần và trung bình hai checkpoint có loss train thấp nhất. Loss gồm 50% CE tích lũy trên bốn ngưỡng thứ bậc, 30% BCE và 20% Huber trên nhóm dương.',
        'SPECTER2 và SciBERT dùng batch 16, LR 2,5e-5. BGE-large dùng batch 8 tích lũy hai lần, LR 1,5e-5. LR đầu dự đoán 1,5e-4. Pilot dùng AUC đầu nhị phân thô. Chỉ ứng viên tốt nhất từ 0,790 trở lên chạy tiếp. Ngưỡng toàn bộ ứng viên phụ là AUC ≥ 0,795, CondRho ≥ 0,540 và CalLL ≤ 1,22.',
        table(['Encoder','AUC fold 0','GiB','Giây','Quyết định'],[[k,r['pilot'],round(r['peak'],2),round(r['wall']),r['decision']] for k,r in t['models'].items()]),
        table(['Encoder',*HEADER],rows),
        table(['Phương án khoa học',*HEADER],[[k,*vals(v)] for k,v in t['sensitivity'].items()]),
        'Sau khi cả hai backbone vượt ngưỡng, so sánh trộn đều từng backbone với trộn logit theo số seed. Chọn 75% SPECTER2 và 25% SciBERT theo điểm tổng hợp paired. Ở L2 mỗi backbone có một seed nên dùng tỷ lệ 50/50. AUC pilot là xác suất nhị phân thô, các ngưỡng 5F áp dụng sau bước giải mã chung.',
        'Kết quả thô giữ xác suất nhị phân và gain từ hai đầu riêng. Sau khi khảo sát seed 42 với nhiệt độ 1 đến 2, chọn 1,5 cho logits nhị phân và thứ bậc. Lấy trung bình đều hai ước lượng p và hai ước lượng gain rồi điều chỉnh phân phối lớp dương để khớp kỳ vọng. Cố định cách giải mã này cho các seed còn lại và L2. Điểm seed 42 có ảnh hưởng từ lựa chọn này.',
        f"Tương quan p giữa nhánh mới và S24 focal là {t['focal_correlations']['p']:.5f}. Quyết định theo điểm tổng hợp paired là "+('giữ 25% S24 focal.' if t['include_focal'] else 'loại S24 focal.')+' Không dùng S24 focal CE, mô hình sinh nội dung hoặc API.',
        '## 2. Kiểm định sạch và kiểm định tác giả',
        table(['Giao thức','Thành phần',*HEADER],diag),
        'base gồm hai đầu S23 đã huấn luyện lại theo cặp hoặc tách tác giả. new là nhánh mới. Các hàng còn lại chỉ đo phần có dự đoán đúng cách chia. AB_C trộn đều logit khoa học và base, C12 dùng tỷ lệ 15/12, D dùng 15/35 sau khi bỏ các thành phần lịch sử và giả định ba nhánh ngang nhau. Không gán điểm của các phép chiếu này cho toàn bộ mô hình. Mọi hàng dùng k = 328 và γ = 0,628.',
        'C12_low và C12_high dùng tỷ lệ 10/12 và 20/12. D12 dùng 15/32. C_nested chỉ có phép chiếu chung AB_C vì trọng số học từ mixed CV không thể dùng để báo điểm sạch.',
        '## 3. Trộn muộn trên nhiều cách chia fold',
        'Trên từng fold ngoài, năm fold trong tạo dự đoán để hiệu chỉnh nhiệt độ và độ lệch từng lớp. Không dùng nhãn fold ngoài. Đổi nhãn fold ngoài cho chênh lệch 0 khi cố định các dự đoán nguồn. Hiệu chỉnh Bayesian theo năm chỉ áp dụng cho LPNMR, chênh lệch ngoài LPNMR bằng 0. Các mô hình lịch sử có thể đã thấy dòng khác của fold ngoài. Đây là mixed CV.',
        'A và B lần lượt xét 816 và 42 bộ trọng số bước 0,05 cho bốn nguồn gồm khoa học, năm encoder cũ, Clean10 và bốn mô hình bảng tầng một có TabICL. Hai nhóm lịch sử dùng trọng số softmax của 40 AUC + 18 CondRho − 16 CalLL trên phần huấn luyện. Clean10 trộn đều hai đầu sạch S23. B bỏ nhóm bảng. Mỗi bộ trọng số được chọn trên phần huấn luyện theo 0,45 AUC + 0,35 CondRho − 0,55 CalLL. Đánh giá đầu năm lớp và trung bình logit 50/50 với đầu kép.',
        'C và C12 chạy Caruana + logistic L2 và đầu kép trên chín nguồn lịch sử cùng giao thức 5×5. Chỉ ba trọng số nối các cách chia theo thứ tự khoa học, 5×5, Clean10. C4 chạy hai đầu trên bốn nguồn đã hiệu chỉnh. C_direct tái hiện phép ghép trực tiếp S24 sau khi bỏ CE, dành riêng cho đối chiếu. Trọng số C4 và C_direct là trung bình hệ số chuẩn hóa của các đầu, có dự trữ 15% Clean10.',
        'D chọn ba tỷ trọng C, S23 mixed_dual, S16H trong fold huấn luyện. D_reference dùng đúng S16H gốc với hai GBDT phần dư v8 và v9 nên không đủ điều kiện nộp. D huấn luyện lại cùng stack Hedge sau khi loại hai nguồn đó. Không dùng S16 Primary. Sàn Clean10 ở D bằng 0,15 wC + 0,20 wS23.',
        'Sau khi C12 chỉ vượt ngưỡng Mean ở hai chính sách trong lượt đầu với SPECTER2, đã thử thêm C12_low và C12_high với 10% và 20% khoa học. C_nested chọn tỷ trọng khoa học từ 10 đến 25% và Clean10 từ 12, 15, 20% trong fold huấn luyện rồi hiệu chỉnh bằng dự đoán nội bộ. D12 dùng C12 thay C và áp sàn 0,12 wC12 + 0,20 wS23 ≥ 0,12. Việc thử thêm cấu hình trên cùng CV có thể làm kết quả lạc quan.',
        'D_nested dùng C_nested làm đầu vào thứ nhất với cùng cận dưới như D12. Các hàng có hậu tố reference đều chứa S16H nguyên bản, chỉ phục vụ đối chiếu. Bảng hiện cấu hình tốt nhất hợp lệ trong mỗi nhánh, hoặc cấu hình đạt điểm cao nhất qua kiểm tra tệp nếu có và ghi rõ khi bị loại.',
        'C_specter lặp lại C_nested chỉ với ba seed SPECTER2 trong nhánh khoa học. Trong bảng kiểm định sạch, hàng C_specter trộn đều logit SPECTER2 với base theo đúng cách chia. Đây là đối chứng về khả năng bổ sung thông tin của SciBERT sau khi mô hình này đã vượt ngưỡng riêng.',
        table(['Nhánh',*HEADER,'Tỷ trọng trung bình','Sàn Clean10','Đủ điều kiện'],rows_cv),
        table(['Fold','Nhánh chọn','Trọng số theo thứ tự trên','Trọng số 5 encoder của A/B'],[
            [i,win,' / '.join(f'{w:.1%}' for w in f[win.removesuffix('_unified')]),
             ' / '.join(f'{w:.1%}' for w in f['P_LEGACY_5ENC']['weights'])] for i,f in enumerate(s['folds'])]),
        'Thứ tự năm encoder là '+', '.join('`'+k+'`' for k in s['legacy'])+'. Nhóm bảng gồm '+', '.join('`'+k+'`' for k in s['tabular'])+'.',
        f"Chọn theo Mean + 0,50 P10 + 0,45 AUC + 0,35 CondRho − 0,55 CalLL. {win} tăng {b['net']:.6f} điểm tổng hợp và {b['mean_gain']:.6f} Mean298 so với no_s25_ft ở cùng chính sách. no_s25_ft bỏ hẳn nhánh khoa học. "+('Với C_specter, no_specter và no_s25_ft trùng nhau.' if win=='C_specter' else f"So với no_specter chỉ giữ SciBERT trong nhánh này, điểm tăng {b['specter_net']:.6f} và Mean298 thay đổi {b['specter_mean']:+.6f}."),
        '## 4. Biên và thứ hạng',
        f"Mỗi nhánh thử 64 chính sách trên 1.000 mẫu 596 bài, mỗi mẫu chia thành hai nửa 298 bài. γ ∈ {{0, 0,35, 0,628, 0,80}}, α ∈ {{0, 0,15}}, k từ 325 đến 332. Chọn theo μ + γp đã điều chỉnh, xếp hạng bằng 10μ gốc. Phương án chọn γ = {b['gamma']}, α = {b['alpha']}, k = {b['k']}. Các mẫu dùng lại bài nên chênh lệch nhỏ có thể đảo chiều.",
        'Hai cột đồng thuận liệt kê các biến động biên giữa S23 và S16H. Chỉ dùng để chẩn đoán.',
        table(['Nhánh','k','Δ S23','Δ S16H','broke_both_drop','broke_both_keep','Δ LD3','ρ LD3'],boundary),
        f"Giữ {audit['by_venue']}. 16/16 tiêu đề bằng 0.",
        '### Định hướng LD4',
        'Không dùng nhãn suy đoán từ Public để sửa từng bài.',
        '## 5. Tái lập CPU',
        '[Cấu hình](../configs/session25_ld3.yaml) · [Mã nguồn](../src/session25/) · [Dự đoán](../artifacts/session25_ld3/oof_and_test_predictions_s25.npz) · [Tóm tắt](../artifacts/session25_ld3/ensemble_summary_s25.json) · [Lưới](../artifacts/session25_ld3/grid.csv) · [Kiểm thử](../tests/test_session25_ld3.py)',
        'Tái lập dùng Python 3.12, uv.lock, mẫu ID, ba bản khóa S16H, S23, S24 và các tệp S25. Huấn luyện lại cần thêm thẻ và metadata S23, phân hoạch, bảng dự đoán S24, cache mô hình S16 và trọng số Hugging Face cục bộ.',
        '```powershell\n'+CMD+'\n```',
        verification.get('tests','Đang kiểm định.') if verification.get('sha256')==s['sha256'] else 'Đang kiểm định.',
        'Báo cáo LMS hạn 22/12/2026 sẽ cập nhật riêng sau khi có kết quả Kaggle.']
    Path('reports/SESSION25.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    sync(s)

if __name__=='__main__': write()
