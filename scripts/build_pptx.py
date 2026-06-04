# -*- coding: utf-8 -*-
"""PPT_DRAFT.md 내용을 .pptx 초안으로 생성 — 다크 시네마틱 + signal-green 테마.

출력: VAIFinalProject/DrivingAssis_발표초안.pptx
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures" / "ppt"
OUT = ROOT / "DrivingAssis_발표초안.pptx"

# ── 테마 ──────────────────────────────────────────────
BG = RGBColor(0x0B, 0x0F, 0x0E)
SIGNAL = RGBColor(0x00, 0xE5, 0x9A)
AMBER = RGBColor(0xFF, 0xB5, 0x47)
WHITE = RGBColor(0xEC, 0xEC, 0xEC)
GREY = RGBColor(0x9A, 0xA3, 0xA0)
CARD = RGBColor(0x15, 0x1B, 0x1A)
HEADBG = RGBColor(0x0F, 0x6E, 0x56)
FONT = "Malgun Gothic"      # 한글 안전 폰트
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _bg(slide):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG


def _box(slide, l, t, w, h):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    return tb, tf


def _set(p, text, size, color, bold=False, font=FONT, align=PP_ALIGN.LEFT):
    p.alignment = align
    r = p.add_run()
    r.text = text
    f = r.font
    f.size = Pt(size)
    f.bold = bold
    f.name = font
    f.color.rgb = color
    return r


def accent_bar(slide, top=1.18):
    sp = slide.shapes.add_shape(1, Inches(0.6), Inches(top), Inches(1.4), Inches(0.06))
    sp.fill.solid(); sp.fill.fore_color.rgb = SIGNAL
    sp.line.fill.background()


def title_slide():
    s = prs.slides.add_slide(BLANK); _bg(s)
    _, tf = _box(s, 0.9, 2.5, 11.5, 2.6)
    _set(tf.paragraphs[0], "DrivingAssis", 60, SIGNAL, bold=True)
    p = tf.add_paragraph(); _set(p, "블랙박스 영상을 운전 코칭 리포트로 바꾸는 AI 서비스", 24, WHITE, bold=True)
    p = tf.add_paragraph(); p.space_before = Pt(18)
    _set(p, "검출(YOLO) + 코칭(VLM) 하이브리드  ·  FVE3011 자동차인공지능 최종 발표", 16, GREY)
    p = tf.add_paragraph(); p.space_before = Pt(8)
    _set(p, "Team DrivingAssis  ·  이지원(Detection) · 박준형(UI/UX) · 김두훈(VLM)", 14, GREY)


def section_slide(kicker, title):
    s = prs.slides.add_slide(BLANK); _bg(s)
    _, tf = _box(s, 0.9, 2.7, 11.5, 2.2)
    _set(tf.paragraphs[0], kicker, 18, SIGNAL, bold=True)
    p = tf.add_paragraph(); _set(p, title, 40, WHITE, bold=True)


def content_slide(title, bullets, fig=None, note=None):
    """bullets: list of (text, level)  level0=주요, level1=하위"""
    s = prs.slides.add_slide(BLANK); _bg(s)
    _, tf = _box(s, 0.6, 0.45, 12.1, 0.9)
    _set(tf.paragraphs[0], title, 28, WHITE, bold=True)
    accent_bar(s)

    body_w = 6.0 if fig else 12.1
    _, bf = _box(s, 0.6, 1.5, body_w, 5.5)
    first = True
    for text, lvl in bullets:
        p = bf.paragraphs[0] if first else bf.add_paragraph()
        first = False
        p.space_after = Pt(6)
        if lvl == 0:
            _set(p, "▍ ", 16, SIGNAL, bold=True)
            _set(p, text, 16, WHITE, bold=True)
        else:
            p.level = 1
            _set(p, "·  ", 14, AMBER)
            _set(p, text, 13.5, RGBColor(0xCF, 0xD6, 0xD3))
    if fig:
        img = FIG / fig
        if img.exists():
            s.shapes.add_picture(str(img), Inches(6.85), Inches(1.7),
                                 width=Inches(6.1))
    if note:
        _, nf = _box(s, 0.6, 6.95, 12.1, 0.5)
        _set(nf.paragraphs[0], note, 11, GREY)


def table_slide(title, headers, rows, col_w=None, note=None, subtitle=None):
    s = prs.slides.add_slide(BLANK); _bg(s)
    _, tf = _box(s, 0.6, 0.45, 12.1, 0.9)
    _set(tf.paragraphs[0], title, 28, WHITE, bold=True)
    accent_bar(s)
    top = 1.6
    if subtitle:
        _, sf = _box(s, 0.6, 1.45, 12.1, 0.5)
        _set(sf.paragraphs[0], subtitle, 14, AMBER, bold=True)
        top = 2.05
    nrow, ncol = len(rows) + 1, len(headers)
    gw = Inches(12.1)
    gh = Inches(min(4.8, 0.55 * nrow))
    tbl_shape = s.shapes.add_table(nrow, ncol, Inches(0.6), Inches(top), gw, gh)
    tbl = tbl_shape.table
    if col_w:
        total = sum(col_w)
        for i, w in enumerate(col_w):
            tbl.columns[i].width = Emu(int(int(gw) * w / total))
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid(); c.fill.fore_color.rgb = HEADBG
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = c.text_frame.paragraphs[0]
        _set(para, h, 13, WHITE, bold=True, align=PP_ALIGN.CENTER)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid(); c.fill.fore_color.rgb = CARD if i % 2 else BG
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = c.text_frame.paragraphs[0]
            bold = (j == 0)
            col = WHITE if j == 0 else RGBColor(0xCF, 0xD6, 0xD3)
            _set(para, str(val), 12, col, bold=bold,
                 align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    if note:
        _, nf = _box(s, 0.6, top + float(gh) / 914400 + 0.15, 12.1, 0.6)
        _set(nf.paragraphs[0], note, 11.5, GREY)


# ════════════════════════════════════════════════════════
#  DECK
# ════════════════════════════════════════════════════════
title_slide()

# PART A — 서비스
section_slide("PART A", "서비스 — 왜 DrivingAssis인가")
content_slide("문제 정의 — 버려지는 블랙박스 영상", [
    ("한국 블랙박스 보급률 88.9% (세계 1위)", 0),
    ("매일 수억 분의 주행 영상이 쌓이지만 그냥 버려진다", 1),
    ("초보운전자: '사고 날 뻔했는데 뭐가 문제였는지' 알려주는 곳이 없다", 0),
    ("기존 ADAS는 실시간 경고만 — 사후 복기·코칭·기록은 공백", 0),
    ("→ 녹화 영상을 자동 분석해 코칭 리포트로 돌려주는 서비스가 없다", 1),
])
content_slide("서비스 한 줄 정의", [
    ("\"블랙박스 영상 한 편 → 한 페이지 운전 리포트, 60초 안에\"", 0),
    ("입력: 블랙박스 영상", 1),
    ("출력: 안전점수 · 위험 타임라인 · 키 모먼트 3컷 · 한국어 코칭", 1),
    ("(데모 GIF — 분석→리포트 전환 시연)", 1),
])

# PART B — 시장
section_slide("PART B", "타겟 시장 — 양면 시장 모델")
content_slide("우리는 양면 시장(Two-Sided Market)을 노린다", [
    ("User(B2C)가 운전 영상을 올리고 코칭을 받는다", 0),
    ("쌓인 주행 데이터를 Customer(B2B)가 분석·집계로 구매한다", 0),
    ("보험·학원·렌터카가 데이터 가치를 지불 → 서비스가 커진다", 1),
    ("데이터가 서비스를 키우는 '플라이휠' 구조", 0),
])
table_slide("User (B2C) — 서비스 사용자",
    ["세그먼트", "누구", "니즈"],
    [["★ 초보운전자(핵심)", "면허 1~3년·장롱면허·첫 차", "운전 실력↑·사고 예방·보험료 절감"],
     ["운전 콘텐츠 제작자", "운전 유튜버·블랙박스 리뷰·Vlog", "영상 자동 분석·위험구간 태깅·제작시간↓"],
     ["커뮤니티 사용자", "네이버카페·보배드림", "객관적 분석·토론 자료"],
     ["법인 차량 운전자", "배달·영업·회사 차량", "안전 교육·운전 습관 개선"]],
    col_w=[2.2, 3.2, 4.0],
    note="진입점은 초보운전자 — 가장 절실하고 보험료 인센티브로 동기가 명확")
table_slide("Customer (B2B) — 돈을 내는 고객",
    ["고객", "예시", "니즈 (우리가 파는 가치)"],
    [["🏦 보험사", "삼성화재·DB손보·현대해상", "사고율 감소·가입자 확보·UBI 고도화"],
     ["🚗 운전학원", "운전면허학원·방문연수", "교육 품질↑·수강생 피드백 자동화"],
     ["🚙 렌터카", "롯데렌터카·SK렌터카", "사고위험 고객 선별·안전운전 유도"],
     ["💬 자동차 커뮤니티", "네이버카페·보배드림", "AI 분석 기능 제공·체류시간 증가"]],
    col_w=[2.2, 3.2, 4.2],
    note="1순위 B2B는 보험사 — 사고율↓ = 손해율↓ 로 ROI가 명확")
content_slide("비즈니스 모델 & 가치 제안", [
    ("B2C — Freemium: 기본 리포트 무료 → 상세 코칭·이력 관리 구독", 0),
    ("B2B — API/라이선스 + UBI 데이터 파트너십(보험사), SaaS(학원·렌터카)", 0),
    ("핵심 차별점: 단순 '검출'이 아니라 VLM 기반 한국어 코칭", 0),
    ("사람이 읽는 피드백 → 행동 변화를 유도", 1),
    ("확장: TTS 음성 코칭 · 모바일 온디바이스 · 학원 B2B", 0),
])

# PART C — 아키텍처/SW
section_slide("PART C", "시스템 아키텍처 & SW")
content_slide("전체 시스템 — 서비스 파이프라인", [
    ("① YOLO 검출 → ② 이벤트 추출 → ③ VLM 코칭 → ④ 리포트", 0),
    ("detector → event_extractor → vlm → scorer+overlay", 1),
    ("설계 철학: 검출은 '재료', VLM 코칭이 최종 제품", 0),
    ("VLM을 위험 이벤트(영상당 5~10회)에만 호출 → 비용·속도·품질 동시 확보", 0),
    ("모듈 교체형: USE_REAL_YOLO / USE_REAL_VLM 환경변수로 모델 스왑", 1),
])
content_slide("VLM 코칭 — 서비스의 차별화 엔진", [
    ("DriveVLM(Tsinghua 2024) 차용 3-stage Chain-of-Thought", 0),
    ("① Scene Description — 도로 상황 묘사", 1),
    ("② Scene Analysis — 초보운전자 관점 위험 분석", 1),
    ("③ Action Planning — 즉시 취할 행동 3단계", 1),
    ("event.type(급근접·보행자·신호변화)을 컨텍스트로 주입 → 위험에 집중", 0),
    ("결과: '차량이 빠르게 가까워졌어요. 안전거리를 확보하세요' 식 한국어 코칭", 0),
])
content_slide("UI / UX (SW 개발)", [
    ("Gradio 4-state 화면 머신: IDLE → UPLOADED → ANALYZING → RESULTS", 0),
    ("다크 시네마틱 디자인 시스템(signal-green 강조, CSS 2,600줄)", 0),
    ("RESULTS: 안전점수 · severity 타임라인 · 키 모먼트 3카드 · 주석 영상", 0),
    ("한글 코칭 PIL 오버레이 · 브라우저 호환 H.264 트랜스코드", 1),
])
content_slide("DEMO (실연)", [
    ("업로드 → ANALYZING(라이브 bbox) → RESULTS(점수·타임라인·코칭) 풀 시연", 0),
    ("(백업 녹화 영상 준비)", 1),
])

# PART D — 데이터
section_slide("PART D", "학습 데이터  (30 pts)")
table_slide("데이터셋 구성 — 두 출처 결합",
    ["출처", "이미지", "annotation", "역할"],
    [["BDD100K (HF subset)", "10,000", "185,930", "도로 주행 장면 메인"],
     ["VZC Traffic-Light", "2,954", "25,497", "신호등 등 소형 객체 보완"],
     ["최종 BDD+VZC", "12,954", "211,427", "road_mix_vzc"]],
    col_w=[3.0, 1.6, 2.0, 3.8],
    note="COCO는 학습 데이터 아님 = Transfer Learning 사전학습 가중치 / 9 클래스")
table_slide("전처리 & 데이터 분리",
    ["Split", "구성", "이미지 수"],
    [["Train", "BDD 70% + VZC train_v1 80%", "8,842"],
     ["Val", "BDD 20% + VZC train_v1 20%", "2,512"],
     ["Test", "BDD 10% + VZC test_v1 100%", "1,600"]],
    col_w=[1.5, 5.0, 2.0],
    subtitle="라벨 포맷 통일(YOLO xywh) · 클래스 9종 리매핑 · 이미지 단위 분리(누수 방지)",
    note="Test의 VZC는 train_v1과 분리된 test_v1 전체(600장) → 데이터 누수 방지")
content_slide("데이터 분석 — 클래스 분포", [
    ("전체 211,427개: car 102,837 / traffic light 52,381 / … / motor 460", 0),
    ("심한 클래스 불균형: car ≈ motor의 약 224배", 0),
    ("→ 소수 클래스(motor·rider·bike) recall 저하 예측 (분석 파트와 연결)", 1),
    ("VZC 추가로 traffic light 52,381개 확보 → 소형 객체 학습 신호 보강", 0),
], fig="fig1_class_distribution.png")

# PART E — 모델
section_slide("PART E", "CNN 모델 & 학습·평가  (30 pts)")
table_slide("모델 선정 + Transfer Learning",
    ["모델", "계열", "역할"],
    [["YOLO26n", "CNN nano", "실시간·엣지 후보"],
     ["YOLO26s", "CNN small", "정확도-속도 균형 후보"],
     ["RT-DETR-l", "Transformer", "정확도 상한선 비교군"]],
    col_w=[2.2, 2.5, 5.0],
    note="세 모델 모두 COCO 사전학습 → BDD+VZC fine-tune (Transfer Learning, pretrained=True)")
content_slide("학습 설정", [
    ("Epochs 50 (patience 15) · imgsz 640(train)/512(test)", 0),
    ("batch 16(n)/4(s,detr) · lr0 0.01 · optimizer auto", 0),
    ("학습/테스트 분리 — Test 1,600장 학습 미사용 → 일반화 평가", 0),
    ("GPU 학습시간: YOLO26n 3.4h · YOLO26s 8.0h · RT-DETR-l 11.6h", 1),
])
table_slide("모델 비교 평가 — Test set (img 512)",
    ["모델", "Precision", "Recall", "mAP@50", "mAP@50-95"],
    [["YOLO26n", "0.575", "0.356", "0.381", "0.208"],
     ["YOLO26s", "0.700", "0.495", "0.545", "0.315"],
     ["RT-DETR-l", "0.683", "0.517", "0.566", "0.324"]],
    col_w=[2.2, 1.8, 1.8, 1.8, 2.0],
    note="RT-DETR 최고, YOLO26s가 96% 성능을 더 가볍게 달성 → 다음 슬라이드 의사결정")
content_slide("Data Augmentation 전후 비교", [
    ("Ultralytics 기본 학습 = augmentation ON → 비교는 기본 vs noAug", 0),
    ("YOLO26n: 0.269 → 0.381  (+0.112)", 1),
    ("RT-DETR-l: 0.493 → 0.566  (+0.073)", 1),
    ("증강은 두 계열 모두 유효, 소형 모델일수록 효과 큼", 0),
], fig="fig3_augmentation_effect.png")
table_slide("🎯 실 서비스엔 어떤 모델? — 3-티어 배포 전략",
    ["티어", "모델", "근거", "적용처"],
    [["기본 서비스", "YOLO26s", "0.545(RT-DETR의 96%)를 저비용·고속으로", "B2C 웹 분석"],
     ["정밀 분석", "RT-DETR-l", "최고 정확도(0.566)", "보험사 사고분석·프리미엄"],
     ["온디바이스", "YOLO26n", "2.1ms 초경량", "모바일·엣지 실시간"]],
    col_w=[1.8, 1.8, 4.0, 3.2],
    note="서비스는 영상당 수천 프레임 처리 → 처리량·비용이 정확도만큼 중요 → YOLO26s 기본값")

# PART F — 분석/마무리
section_slide("PART F", "분석 & 결론  (20 pts)")
table_slide("학습 결과 & 처리속도 분석",
    ["모델", "추론(GPU)", "추정 FPS", "학습시간"],
    [["YOLO26n", "2.1 ms", "~476", "3.4 h"],
     ["YOLO26s", "측정(bench_speed.py)", "—", "8.0 h"],
     ["RT-DETR-l", "10.6 ms", "~94", "11.6 h"]],
    col_w=[2.2, 3.0, 2.0, 2.0],
    subtitle="Precision↑ Recall↓ → 미검출이 주 에러, 소수 클래스에서 두드러짐(불균형과 연결)",
    note="전 모델 실시간(30 FPS) 충족 → 티어 선택은 정확도/비용 트레이드오프")
content_slide("결론 & 개선사항", [
    ("객체검출은 수단, VLM 코칭 서비스가 결과물 — '진짜 쓸 것 같은 앱'", 0),
    ("실 서비스 검출 기본값 = YOLO26s (정밀 RT-DETR / 온디바이스 26n 병행)", 0),
    ("Transfer Learning + BDD·VZC + augmentation으로 제한된 데이터에서 성능 확보", 0),
    ("개선: 클래스 불균형 완화 · 실제 Qwen2.5-VL 연동 · TTS 음성 코칭", 1),
    ("개선: 모바일 온디바이스 실증 · 보험사 UBI 파일럿 → 데이터 플라이휠", 1),
])
content_slide("마무리 / Q&A", [
    ("\"버려지던 블랙박스 영상을, 운전을 바꾸는 코칭으로\"", 0),
    ("데모 링크/QR · 팀 역할 분담", 1),
])

prs.save(str(OUT))
print("saved:", OUT, "| slides:", len(prs.slides._sldIdLst))
