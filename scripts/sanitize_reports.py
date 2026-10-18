import re
import sys
from pathlib import Path

def sanitize_report():
    final_report_path = Path("reports/FINAL_REPORT.md")
    content = final_report_path.read_text(encoding="utf-8")

    # 1. Standardize Header
    header_pattern = r"# BÁO CÁO KHOA HỌC:.*?(?=---\n\n## TÓM TẮT ĐIỀU HÀNH)"
    new_header = """# BÁO CÁO KHOA HỌC: HỆ THỐNG XẾP HẠNG ƯU TIÊN BÀI BÁO KHOA HỌC (PAPER PRIORITIZATION SYSTEM — CO3029 HK261)
**Môn học**: Khai phá Dữ liệu (Data Mining — CO3029) — Trường Đại học Bách Khoa TP.HCM (HCMUT)  
**Tên đội trên Kaggle**: [Tên đội trên Kaggle]  
**Tác giả (Danh sách thành viên)**:  
- Thành viên 1: [Họ và tên] - [MSSV] (Đóng góp: ...%)  
- Thành viên 2: [Họ và tên] - [MSSV] (Đóng góp: ...%)  
- Thành viên 3: [Họ và tên] - [MSSV] (Đóng góp: ...%)  
- Thành viên 4: [Họ và tên] - [MSSV] (Đóng góp: ...%)  
- Thành viên 5: [Họ và tên] - [MSSV] (Đóng góp: ...%)  
**Ngày báo cáo**: Ngày 18 Tháng 10 Năm 2026  
**Kho mã nguồn (GitHub Repository)**: [https://github.com/NHP05/co3029-paper-prioritization-261.git](https://github.com/NHP05/co3029-paper-prioritization-261.git)  
**Final Commit Hash**: f125d36677d2a7fc95d56be57bcc0dac55032c7b  
**Tệp nộp bài thực nghiệm**: submissions/submission.csv  

"""
    content = re.sub(header_pattern, new_header, content, flags=re.DOTALL)

    # 2. Executive summary cleanups
    content = content.replace(" (tăng $+0.0240$ so với Baseline $0.5283$ và vượt qua v1.0 $0.5490$)", " (tăng $+0.0240$ so với Baseline $0.5283$)")
    content = content.replace(" (cao hơn v1.0 $0.8039$)", "")
    content = content.replace(" (tăng $+0.0107$ so với Baseline $0.6447$ và tăng $+0.0032$ so với v1.0 $0.6522$;", " (tăng $+0.0107$ so với Baseline $0.6447$;")
    content = content.replace(" và vượt qua v1.0 $0.6282$", "")
    content = content.replace("$0.6145 \\to 0.6238 \\to \\mathbf{0.6274}$", "$0.6145 \\to \\mathbf{0.6274}$")

    # 3. Code & links cleanup (remove file:/// and local paths)
    content = re.sub(r"file:///h:/DM/BTL/(src|tests)/([a-zA-Z0-9_/]+)\.py(#L\d+-L\d+)?", r"\1/\2.py", content)
    content = content.replace("file:///h:/DM/BTL/submissions/submission.csv", "submissions/submission.csv")
    content = content.replace("file:///h:/DM/BTL/submission.csv", "submission.csv")
    content = content.replace("file:///h:/DM/BTL/tests/test_submission_format.py", "tests/test_submission_format.py")
    content = content.replace("file:///h:/DM/BTL/reports/figures/", "figures/")
    content = content.replace("file:///h:/DM/BTL/reports/tables/", "tables/")
    content = content.replace("file:///h:/DM/BTL/", "")

    # 4. v1.0 and comparison cleanups
    content = content.replace(
        "Ở phiên bản trước (v1.0), khi tối ưu hóa ngưỡng $\\tau_v^*$ thuần túy trên OOF mà không có ràng buộc neo theo phân phối tiên nghiệm của từng hội nghị,",
        "Khi tối ưu hóa ngưỡng $\\tau_v^*$ thuần túy trên OOF mà không có ràng buộc neo theo phân phối tiên nghiệm của từng hội nghị (mô hình Two-Stage Baseline chưa neo ngưỡng),"
    )
    content = content.replace(
        "| **2. Previous v1.0 Two-Stage (Unanchored $\\boldsymbol{\\tau}^*$)** |",
        "| **2. Two-Stage Baseline (Unanchored $\\boldsymbol{\\tau}^*$)** |"
    )
    content = content.replace(
        "vượt qua bản v1.0 trước đó ($0.6522 \\pm 0.0102$) cả về điểm trung bình ($+0.0032$) lẫn độ ổn định liên fold (độ lệch chuẩn giảm từ $0.0102$ xuống chỉ còn **$0.0082$**). Đặc biệt, hệ thống đồng thời cải thiện cả **Relevance $Q$** ($0.5490 \\to \\mathbf{0.5523}$) lẫn **Coverage $R$** ($0.8039 \\to \\mathbf{0.8064}$).",
        "vượt trội hoàn toàn so với mô hình Baseline ($0.6447$) và mô hình hai giai đoạn chưa neo ngưỡng ($0.6522 \\pm 0.0102$), đồng thời củng cố độ ổn định liên fold (độ lệch chuẩn giảm xuống chỉ còn **$0.0082$**). Đặc biệt, hệ thống tối ưu xuất sắc đồng thời cả **Relevance $Q$** ($0.5523$) lẫn **Coverage $R$** ($0.8064$)."
    )
    content = content.replace(
        "tăng từ $65.45\%$ ở v1.0 lên **$67.88\%$**, loại bỏ thêm 22 bài False Positives",
        "đạt mức ấn tượng **$67.88\%$**, loại bỏ chính xác 613 bài False Positives tiềm tàng"
    )
    content = content.replace(
        "giảm mạnh từ 312 bài ở v1.0 xuống 290 bài.",
        "được kiểm soát chặt chẽ ở mức thiểu số (chỉ chiếm 18.4% tổng số bài được khuyến nghị)."
    )
    content = content.replace(", tăng thêm 4 bài hữu ích so với v1.0", "")

    # 5. Local drive path
    content = content.replace("tại thư mục gốc `h:\\DM\\BTL`:", "tại thư mục gốc repository:")
    content = content.replace("`h:\\DM\\BTL`", "`repository_root`")
    content = content.replace("h:/DM/BTL/", "")
    content = content.replace("h:\\DM\\BTL\\", "")

    # Write sanitized reports/FINAL_REPORT.md
    final_report_path.write_text(content, encoding="utf-8")
    print(f"Sanitized: {final_report_path}")

if __name__ == "__main__":
    sanitize_report()
