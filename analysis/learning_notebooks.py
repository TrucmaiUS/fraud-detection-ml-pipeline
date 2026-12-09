"""Polish and execute retained introductory notebooks without repeating research.

Only public aggregates and synthetic preprocessing fixtures are used. The original
historical findings and report images remain intact. Vietnamese narratives are local.
"""
import argparse
import hashlib
from pathlib import Path
import platform
import nbformat as nbf
from nbclient import NotebookClient

GUARD = '''
from contextlib import ExitStack
from unittest.mock import patch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from analysis.presentation import style, COLORS
style()
def no_classifier_fit(*args, **kwargs):
    raise AssertionError('No classifier fits in presentation walkthroughs')
classifier_fit_guards = ExitStack()
for cls in (LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, MLPClassifier, DummyClassifier):
    for method in ('fit', 'partial_fit'):
        if hasattr(cls, method):
            classifier_fit_guards.enter_context(patch.object(cls, method, no_classifier_fit))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suffix', default='', choices=['', '_VI'])
    parser.add_argument('--book', choices=['01_data_audit_and_eda', '02_feature_engineering_and_preprocessing'])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in ('01_data_audit_and_eda', '02_feature_engineering_and_preprocessing'):
        if args.book and args.book != name: continue
        english = nbf.read(root/'notebooks'/f'{name}.ipynb', as_version=4)
        book = nbf.read(root/'notebooks'/f'{name}{args.suffix}.ipynb', as_version=4)
        # Markdown-only reading guides do not change historical evidence or findings.
        book.cells = [c for c in book.cells if not c.id.startswith('presentation-')]
        english.cells = [c for c in english.cells if not c.id.startswith('presentation-')]
        if args.suffix:
            source_code = [c.source for c in english.cells if c.cell_type == 'code']
            assert len(source_code) == sum(c.cell_type == 'code' for c in book.cells)
            for c, source in zip([c for c in book.cells if c.cell_type == 'code'], source_code):
                c.source = source
        intro = ('''## Cách đọc trong hệ thống cuối cùng

Notebook này giữ lại nghiên cứu lịch sử: các câu “chưa triển khai” mô tả thời điểm nghiên cứu,
không phải trạng thái hệ thống hiện tại. Core scoring đã được kiểm chứng; monitoring vẫn là
extension thử nghiệm, tắt mặc định. Đọc 01 → 02 → 03 → 04 → 05 → 06 để đi từ vấn đề đến vận hành.
Mỗi phần gồm câu hỏi, khái niệm, code/bằng chứng, diễn giải và giới hạn. Không fit classifier mới.
''' if args.suffix else '''## Reading this in the completed system

This notebook preserves historical research. Statements about work not yet implemented
describe that research stage, not the current release. Core scoring is verified; monitoring
remains experimental and disabled by default. Read 01 → 02 → 03 → 04 → 05 → 06 for the
problem, representation, evaluation, execution, reliability and monitoring. Each section
connects a question, concept, code/evidence, interpretation and limitation. No classifier fits.
''')
        concepts = ('''## Kết nối khái niệm, code và quyết định

- **Đơn vị độc lập:** session cùng account có phụ thuộc; 646 positives không tương đương
  646 khách hàng gian lận độc lập. Grouped CV ngăn account xuất hiện ở cả train và validation.
- **Descriptive association:** tương quan/variance mô tả dữ liệu, không chứng minh nhân quả;
  ddof=1 là sample SD, không phải confidence interval. Class-normalized histogram so sánh
  hình dạng, không biểu diễn prevalence; đọc mẫu số trước khi so sánh.
- **Recovery và eligibility:** code giữ phần thông tin hợp lệ; missing không tự động là fraud.
  Có score khác với score xếp hạng tốt. Chỉ score khi identity và thông tin quan sát đủ trước imputation.
- **Train-only fit:** extractor deterministic; median/scaler/vocabulary học trên training partition.
  Synthetic preprocessing fits ở notebook 02 minh họa cơ chế, không fit classifier hay dùng actual data.

Code: [audit](../analysis/audit.py), [splits](../analysis/splits.py),
[features](../src/fraud_pipeline/features.py), [validation](../src/fraud_pipeline/validation.py),
[preprocessing](../src/fraud_pipeline/preprocessing.py). Quyết định cuối: shared semantics,
account-disjoint development CV và major-only UA LR; xem [03](03_model_training_and_evaluation.ipynb).
Giới hạn: dominant accounts, repeated development, unknown source semantics và không có untouched test.
''' if args.suffix else '''## Connect the concepts, code and decisions

- **Independent unit:** sessions within an account are dependent; 646 positives do not mean
  646 independent fraudulent customers. Grouped CV prevents direct account sharing.
- **Descriptive association:** correlations/variance describe observations, not causality.
  ddof=1 is sample SD, not a confidence interval. Class-normalized histograms compare shapes,
  not prevalence; inspect denominators before comparing.
- **Recovery and eligibility:** preserve valid information; missingness is not inherently fraud.
  Producing a score differs from ranking well. Identity and substantive observed information
  must suffice before imputation can happen.
- **Train-only fitting:** extraction is deterministic; medians/scalers/vocabulary learn only
  from the training partition. Notebook 02 fits synthetic preprocessing fixtures to teach
  mechanics; it does not fit classifiers or actual-data preprocessing.

Implementation: [audit](../analysis/audit.py), [splits](../analysis/splits.py),
[features](../src/fraud_pipeline/features.py), [validation](../src/fraud_pipeline/validation.py),
[preprocessing](../src/fraud_pipeline/preprocessing.py). Final decisions: shared semantics,
account-disjoint development CV and major-only UA LR; continue to
[03](03_model_training_and_evaluation.ipynb). Dominant accounts, repeated development,
unknown source semantics and the lack of an untouched test remain limitations.
''')
        intro_cell = nbf.v4.new_markdown_cell(intro, id='presentation-intro')
        end_cell = nbf.v4.new_markdown_cell(concepts, id='presentation-concepts')
        book.cells.insert(1, intro_cell); book.cells.append(end_cell)
        first = True
        for c in book.cells:
            if c.cell_type != 'code': continue
            if first:
                # Remove only the exact prior guard on idempotent re-execution.
                c.source = c.source.removeprefix(GUARD)
                c.source = GUARD + c.source
                first = False
            # Historical fixture code stays; presentation colors follow one shared style.
            if 'plt.rcParams.update' in c.source:
                start = c.source.index('plt.rcParams.update')
                stop = c.source.index('COLORS = ', start)
                end = c.source.index('\n', stop)
                c.source = c.source[:start] + 'style()\n' + c.source[end+1:]
            if "sensor_plot.plot.bar(ax=axes[1]" in c.source and 'presentation legend' not in c.source:
                c.source = c.source.replace('fig.tight_layout(); plt.show(); plt.close(fig)',
                    "# presentation legend: keep labels clear of sensor bars\naxes[1].legend(loc='upper left', bbox_to_anchor=(1,1), title='Dataset')\nfig.tight_layout(); plt.show(); plt.close(fig)")
            c.outputs = []; c.execution_count = None
        NotebookClient(book, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(root)}}).execute()
        book.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                         'language_info': {'name': 'python', 'version': platform.python_version()}}
        for i, c in enumerate(book.cells):
            c.metadata = {}
            if not c.id.startswith('presentation-'): c.id = hashlib.sha256(f'{name}:{i}'.encode()).hexdigest()[:12]
            for output in c.get('outputs', []):
                if output.output_type == 'error': raise RuntimeError('Notebook error')
                if 'metadata' in output: output.metadata = {}
        nbf.validate(book)
        nbf.write(book, root/'notebooks'/f'{name}{args.suffix}.ipynb')
        print(f'{name}{args.suffix}: fresh kernel, {sum(c.cell_type=="code" for c in book.cells)} code cells, no classifier fits', flush=True)


if __name__ == '__main__':
    main()
